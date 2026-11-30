"""Two-stage Fire & Smoke detection + SigLIP 2 semantic verification pipeline."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

from semantic_verifier.models.detector_loader import DetectorPrediction, FrozenR3E6Detector
from semantic_verifier.models.semantic_recognizer import (
    DecisionConfig,
    SemanticResult,
    SigLIP2SemanticRecognizer,
)
from semantic_verifier.models.siglip2_loader import SigLIP2Bundle, load_siglip2_model
from semantic_verifier.preprocessing.crop_extractor import extract_candidate_crop


@dataclass
class VerifiedDetectionRecord:
    """Full audit record for a single R3-E6 candidate detection."""

    detector_class: str
    detector_class_id: int
    detector_confidence: float
    bbox_xyxy: list[float]
    crop_xyxy: list[int] | None
    verifier_category: str | None
    verifier_score: float | None
    best_fire_score: float | None
    best_smoke_score: float | None
    highest_negative_category: str | None
    highest_negative_score: float | None
    margin: float | None
    final_class: str
    decision: str  # "ACCEPT" | "REJECT"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameVerificationOutput:
    """Complete output of the two-stage pipeline for one image or video frame."""

    width: int
    height: int
    mode: str  # "detector_only" | "detector_plus_verifier"
    detector_time_ms: float
    verifier_time_ms: float
    total_time_ms: float
    records: list[VerifiedDetectionRecord] = field(default_factory=list)

    @property
    def accepted(self) -> list[VerifiedDetectionRecord]:
        return [r for r in self.records if r.decision == "ACCEPT"]

    @property
    def rejected(self) -> list[VerifiedDetectionRecord]:
        return [r for r in self.records if r.decision == "REJECT"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "mode": self.mode,
            "detector_time_ms": round(self.detector_time_ms, 2),
            "verifier_time_ms": round(self.verifier_time_ms, 2),
            "total_time_ms": round(self.total_time_ms, 2),
            "total_candidates": len(self.records),
            "accepted_count": len(self.accepted),
            "rejected_count": len(self.rejected),
            "detections": [r.to_dict() for r in self.records],
        }


class TwoStageVerificationPipeline:
    """Combines frozen R3-E6 YOLOv8s with optional pretrained SigLIP 2 semantic verification."""

    def __init__(
        self,
        config_path: str | Path,
        verifier_enabled: bool | None = None,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.base_dir = self.config_path.parent.parent
        with self.config_path.open("r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        det_cfg = self.cfg["detector"]
        weights_path = Path(det_cfg["weights_path"])
        if not weights_path.is_absolute():
            weights_path = self.base_dir / weights_path
        conf_thr = conf_threshold if conf_threshold is not None else det_cfg.get("conf_threshold", 0.25)
        iou_thr = iou_threshold if iou_threshold is not None else det_cfg.get("iou_threshold", 0.70)
        self.detector = FrozenR3E6Detector(
            weights_path=weights_path,
            expected_sha256=det_cfg.get("expected_sha256"),
            strict_checksum=det_cfg.get("strict_checksum", True),
            device=det_cfg.get("device", "auto"),
            precision=det_cfg.get("precision", "fp16"),
            imgsz=det_cfg.get("imgsz", 768),
            conf_threshold=conf_thr,
            iou_threshold=iou_thr,
            max_det=det_cfg.get("max_det", 300),
            class_names={int(k): v for k, v in det_cfg["class_names"].items()},
        )

        v_cfg = self.cfg["verifier"]
        self.verifier_enabled = (
            bool(verifier_enabled) if verifier_enabled is not None else bool(v_cfg.get("enabled", True))
        )

        self.siglip_bundle: SigLIP2Bundle | None = None
        self.recognizer: SigLIP2SemanticRecognizer | None = None

        if self.verifier_enabled:
            model_id = str(v_cfg["model_id"])
            local_siglip_dir = self.base_dir / "weights" / "siglip2-base-patch16-224"
            if model_id == "google/siglip2-base-patch16-224" and local_siglip_dir.is_dir():
                model_id = str(local_siglip_dir)
            self.siglip_bundle = load_siglip2_model(
                model_id=model_id,
                device=v_cfg.get("device", "auto"),
                precision=v_cfg.get("precision", "fp16"),
            )
            cat_cfg_path = Path(v_cfg["categories_config"])
            if not cat_cfg_path.is_absolute():
                cat_cfg_path = self.base_dir / cat_cfg_path
            d_cfg = self.cfg["decision"]
            dec_config = DecisionConfig(
                aggregation=d_cfg.get("aggregation", "max"),
                score_mode=d_cfg.get("score_mode", "logit"),
                fire_threshold=float(d_cfg.get("fire_threshold", 0.0)),
                smoke_threshold=float(d_cfg.get("smoke_threshold", 0.0)),
                min_margin=float(d_cfg.get("min_margin", 0.0)),
                unknown_max_score=float(d_cfg.get("unknown_max_score", -1e9)),
                require_detector_class_match=bool(d_cfg.get("require_detector_class_match", False)),
            )
            self.recognizer = SigLIP2SemanticRecognizer(
                bundle=self.siglip_bundle,
                categories_config_path=cat_cfg_path,
                decision_config=dec_config,
                batch_size=int(v_cfg.get("batch_size", 32)),
            )

        c_cfg = self.cfg.get("crop", {})
        self.expansion_factor = float(c_cfg.get("expansion_factor", 1.4))
        self.min_crop_size_px = int(c_cfg.get("min_crop_size_px", 16))
        self.preserve_aspect_ratio = bool(c_cfg.get("preserve_aspect_ratio", True))
        self.two_view_enabled = bool(c_cfg.get("two_view_enabled", False))
        self.two_view_context_factor = float(c_cfg.get("two_view_context_factor", 1.5))
        self.two_view_weight_tight = float(c_cfg.get("two_view_weight_tight", 0.80))

    def process_frame(self, image_bgr: np.ndarray) -> FrameVerificationOutput:
        """Run Mode A (detector-only) or Mode B (detector + SigLIP 2) on a BGR image."""
        t_start = time.perf_counter()
        h, w = image_bgr.shape[:2]
        dets, det_ms = self.detector.predict(image_bgr)

        if not self.verifier_enabled or self.recognizer is None:
            records = [
                VerifiedDetectionRecord(
                    detector_class=d.class_name,
                    detector_class_id=d.class_id,
                    detector_confidence=round(d.confidence, 4),
                    bbox_xyxy=[round(d.x1, 2), round(d.y1, 2), round(d.x2, 2), round(d.y2, 2)],
                    crop_xyxy=None,
                    verifier_category=None,
                    verifier_score=None,
                    best_fire_score=None,
                    best_smoke_score=None,
                    highest_negative_category=None,
                    highest_negative_score=None,
                    margin=None,
                    final_class=d.class_name,
                    decision="ACCEPT",
                    reason="Detector-only mode (verifier disabled)",
                )
                for d in dets
            ]
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return FrameVerificationOutput(
                width=w,
                height=h,
                mode="detector_only",
                detector_time_ms=det_ms,
                verifier_time_ms=0.0,
                total_time_ms=total_ms,
                records=records,
            )

        if not dets:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return FrameVerificationOutput(
                width=w,
                height=h,
                mode="detector_plus_verifier",
                detector_time_ms=det_ms,
                verifier_time_ms=0.0,
                total_time_ms=total_ms,
                records=[],
            )

        t_ver = time.perf_counter()
        extracted = [
            extract_candidate_crop(
                image_bgr,
                d.x1,
                d.y1,
                d.x2,
                d.y2,
                expansion_factor=self.expansion_factor,
                min_crop_size_px=self.min_crop_size_px,
                preserve_aspect_ratio=self.preserve_aspect_ratio,
            )
            for d in dets
        ]
        crops_rgb = [ec.image_rgb for ec in extracted]
        det_classes = [d.class_name for d in dets]

        if self.two_view_enabled:
            crops_context_rgb = [
                extract_candidate_crop(
                    image_bgr,
                    d.x1,
                    d.y1,
                    d.x2,
                    d.y2,
                    expansion_factor=self.two_view_context_factor,
                    min_crop_size_px=self.min_crop_size_px,
                    preserve_aspect_ratio=self.preserve_aspect_ratio,
                ).image_rgb
                for d in dets
            ]
            n_dets = len(dets)
            l_all = self.recognizer.compute_prompt_logits_batch(crops_rgb + crops_context_rgb)
            l_tight = l_all[:n_dets]
            l_context = l_all[n_dets:]
            w_tight = self.two_view_weight_tight
            l_blend = w_tight * l_tight + (1.0 - w_tight) * l_context
            p_blend = torch.sigmoid(l_blend)
            sem_results = [
                self.recognizer.evaluate_from_prompt_scores(lg, pr, dcls)
                for lg, pr, dcls in zip(l_blend.tolist(), p_blend.tolist(), det_classes)
            ]
        else:
            sem_results: list[SemanticResult] = self.recognizer.recognize_batch(crops_rgb, det_classes)
        ver_ms = (time.perf_counter() - t_ver) * 1000.0

        records: list[VerifiedDetectionRecord] = []
        for d, ec, sr in zip(dets, extracted, sem_results):
            records.append(
                VerifiedDetectionRecord(
                    detector_class=d.class_name,
                    detector_class_id=d.class_id,
                    detector_confidence=round(d.confidence, 4),
                    bbox_xyxy=[round(d.x1, 2), round(d.y1, 2), round(d.x2, 2), round(d.y2, 2)],
                    crop_xyxy=list(ec.crop_xyxy),
                    verifier_category=sr.top_category,
                    verifier_score=round(sr.top_score, 6),
                    best_fire_score=round(sr.best_fire_score, 6),
                    best_smoke_score=round(sr.best_smoke_score, 6),
                    highest_negative_category=sr.best_negative_category,
                    highest_negative_score=round(sr.best_negative_score, 6),
                    margin=round(sr.margin, 6),
                    final_class=sr.final_class,
                    decision=sr.decision,
                    reason=sr.reason,
                )
            )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return FrameVerificationOutput(
            width=w,
            height=h,
            mode="detector_plus_verifier",
            detector_time_ms=det_ms,
            verifier_time_ms=ver_ms,
            total_time_ms=total_ms,
            records=records,
        )


def draw_verification_overlay(
    image_bgr: np.ndarray,
    output: FrameVerificationOutput,
    show_rejected: bool = True,
) -> np.ndarray:
    """Draw accepted Fire/Smoke boxes and rejected candidate boxes with semantic labels."""
    vis = image_bgr.copy()
    for rec in output.records:
        x1, y1, x2, y2 = [int(round(v)) for v in rec.bbox_xyxy]
        if rec.decision == "ACCEPT":
            color = (0, 60, 255) if rec.final_class == "fire" else (255, 200, 0)
            thickness = 2
            if rec.verifier_category is not None:
                label = (
                    f"ACCEPT {rec.final_class.upper()} "
                    f"(det={rec.detector_confidence:.2f}, {rec.verifier_category}:{rec.verifier_score:.2f})"
                )
            else:
                label = f"{rec.final_class.upper()} {rec.detector_confidence:.2f}"
        else:
            if not show_rejected:
                continue
            color = (160, 160, 160)
            thickness = 1
            label = (
                f"REJECT {rec.detector_class}->{rec.verifier_category} "
                f"(det={rec.detector_confidence:.2f}, neg={rec.highest_negative_score:.2f})"
            )

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 6, ty), color, -1)
        text_color = (255, 255, 255) if rec.decision == "ACCEPT" else (20, 20, 20)
        cv2.putText(vis, label, (x1 + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

    return vis
