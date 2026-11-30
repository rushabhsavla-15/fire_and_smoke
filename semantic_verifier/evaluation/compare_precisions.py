"""Compare FP32 vs FP16 for the final Two-Stage Pipeline (R3-E6 + SigLIP 2 V3) on 2_stage/val."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_verifier.evaluation.evaluate_val import evaluate_predictions, load_labelme_gt
from semantic_verifier.inference.verification_pipeline import TwoStageVerificationPipeline


def run_precision_eval(
    val_dir: Path,
    base_cfg: dict[str, Any],
    precision: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run the two-stage pipeline at a given precision ('fp32' or 'fp16') on val_dir."""
    cfg = json.loads(json.dumps(base_cfg))
    cfg["detector"]["precision"] = precision
    cfg["verifier"]["precision"] = precision
    # Resolve relative categories_config to absolute path so temp config works anywhere
    cat_cfg = Path(cfg["verifier"]["categories_config"])
    if not cat_cfg.is_absolute():
        cfg["verifier"]["categories_config"] = str(ROOT / cat_cfg)

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
        yaml.safe_dump(cfg, tmp)
        tmp_path = Path(tmp.name)

    try:
        pipeline = TwoStageVerificationPipeline(tmp_path, verifier_enabled=True)
    finally:
        tmp_path.unlink(missing_ok=True)

    image_paths = sorted(
        p for p in val_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    image_records: list[dict[str, Any]] = []
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    det_times: list[float] = []
    ver_times: list[float] = []
    tot_times: list[float] = []
    per_image_preds: dict[str, dict[str, Any]] = {}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_wall0 = time.perf_counter()
    with torch.inference_mode():
        for img_path in image_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            gts = load_labelme_gt(img_path.with_suffix(".json"))
            out = pipeline.process_frame(img)

            det_times.append(out.detector_time_ms)
            ver_times.append(out.verifier_time_ms)
            tot_times.append(out.total_time_ms)

            all_preds = [r.to_dict() for r in out.records]
            accepted_preds = [r.to_dict() for r in out.accepted]
            rec = {
                "image": str(img_path),
                "video": img_path.parent.name,
                "gts": gts,
                "all_preds": all_preds,
                "accepted_preds": accepted_preds,
            }
            image_records.append(rec)
            by_video[img_path.parent.name].append(rec)
            per_image_preds[str(img_path.relative_to(val_dir))] = {
                "accepted": accepted_preds,
                "all": all_preds,
            }

    wall_sec = time.perf_counter() - t_wall0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    metrics = evaluate_predictions(image_records, use_accepted_only=True)
    per_video = {
        vname: {
            "frames": len(by_video[vname]),
            **evaluate_predictions(by_video[vname], use_accepted_only=True),
        }
        for vname in sorted(by_video.keys())
    }

    det_arr = np.asarray(det_times, dtype=np.float64)
    tot_arr = np.asarray(tot_times, dtype=np.float64)
    ver_det_arr = np.asarray(
        [v for v, r in zip(ver_times, image_records) if r["all_preds"]],
        dtype=np.float64,
    )

    result = {
        "precision": precision,
        "detector_use_half": pipeline.detector.use_half,
        "verifier_dtype": str(pipeline.siglip_bundle.dtype) if pipeline.siglip_bundle else None,
        "images_evaluated": len(image_records),
        "wall_time_sec": round(wall_sec, 2),
        "throughput_fps": round(len(image_records) / wall_sec, 2) if wall_sec > 0 else 0.0,
        "peak_vram_mb": peak_vram_mb,
        "metrics": metrics,
        "per_video": per_video,
        "latency_ms": {
            "mean_detector_ms": round(float(det_arr.mean()), 2),
            "p95_detector_ms": round(float(np.percentile(det_arr, 95)), 2),
            "mean_verifier_ms_all_frames": round(float(np.mean(ver_times)), 2),
            "mean_verifier_ms_frames_with_dets": round(float(ver_det_arr.mean()), 2) if ver_det_arr.size else 0.0,
            "mean_total_ms": round(float(tot_arr.mean()), 2),
            "p95_total_ms": round(float(np.percentile(tot_arr, 95)), 2),
        },
    }

    del pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result, per_image_preds


def compute_score_agreement(
    preds_fp32: dict[str, dict[str, Any]],
    preds_fp16: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Measure decision & verifier score consistency between FP32 and FP16."""
    exact_accepted_count_match = 0
    total_images = len(preds_fp32)
    score_diffs: list[float] = []
    det_conf_diffs: list[float] = []
    decision_matches = 0
    decision_total = 0

    for rel_path, d32 in preds_fp32.items():
        d16 = preds_fp16.get(rel_path, {"accepted": [], "all": []})
        if len(d32["accepted"]) == len(d16["accepted"]):
            exact_accepted_count_match += 1

        # Match candidates by closest bbox in same image when counts align
        all32 = d32["all"]
        all16 = d16["all"]
        if len(all32) == len(all16):
            for r32, r16 in zip(all32, all16):
                decision_total += 1
                if r32["decision"] == r16["decision"]:
                    decision_matches += 1
                if r32["verifier_score"] is not None and r16["verifier_score"] is not None:
                    score_diffs.append(abs(float(r32["verifier_score"]) - float(r16["verifier_score"])))
                det_conf_diffs.append(abs(float(r32["detector_confidence"]) - float(r16["detector_confidence"])))

    return {
        "images_with_identical_accepted_count": exact_accepted_count_match,
        "total_images": total_images,
        "image_accepted_count_match_pct": round(exact_accepted_count_match / max(1, total_images) * 100.0, 2),
        "matched_candidate_decisions": decision_matches,
        "total_matched_candidates": decision_total,
        "candidate_decision_agreement_pct": round(decision_matches / max(1, decision_total) * 100.0, 2),
        "mean_abs_verifier_score_diff": round(float(np.mean(score_diffs)), 5) if score_diffs else 0.0,
        "max_abs_verifier_score_diff": round(float(np.max(score_diffs)), 5) if score_diffs else 0.0,
        "mean_abs_detector_conf_diff": round(float(np.mean(det_conf_diffs)), 5) if det_conf_diffs else 0.0,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--val-dir", default=str(ROOT / "val"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "verifier_config_v3.yaml"))
    parser.add_argument("--out", default=str(ROOT / "results" / "val_evaluation_fp16" / "fp16_vs_fp32_report.json"))
    args = parser.parse_args()

    val_dir = Path(args.val_dir)
    base_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    res_fp32, preds_fp32 = run_precision_eval(val_dir, base_cfg, "fp32")
    res_fp16, preds_fp16 = run_precision_eval(val_dir, base_cfg, "fp16")
    agreement = compute_score_agreement(preds_fp32, preds_fp16)

    report = {
        "dataset": str(val_dir),
        "config": str(args.config),
        "model": "R3-E6 + SigLIP 2 V3 (Two-Stage)",
        "fp32": res_fp32,
        "fp16": res_fp16,
        "agreement": agreement,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
