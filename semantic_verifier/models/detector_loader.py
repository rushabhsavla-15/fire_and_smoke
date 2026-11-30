"""Frozen R3-E6 YOLOv8s detector loader and inference wrapper."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO


@dataclass
class DetectorPrediction:
    """Single detection from R3-E6 YOLOv8s in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_torch_device(device_spec: str = "auto") -> str:
    spec = (device_spec or "auto").strip().lower()
    if spec == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if spec.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return spec


class FrozenR3E6Detector:
    """Wrapper around the frozen R3-E6 YOLOv8s detector."""

    def __init__(
        self,
        weights_path: str | Path,
        expected_sha256: str | None = None,
        strict_checksum: bool = True,
        device: str = "auto",
        precision: str = "fp16",
        imgsz: int = 768,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.70,
        max_det: int = 300,
        class_names: dict[int, str] | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"R3-E6 weights not found: {self.weights_path}")

        self.weights_sha256 = compute_sha256(self.weights_path)
        if strict_checksum and expected_sha256 and self.weights_sha256 != expected_sha256:
            raise ValueError(
                f"SHA256 mismatch for {self.weights_path}: "
                f"expected {expected_sha256}, got {self.weights_sha256}"
            )

        self.device = resolve_torch_device(device)
        prec = (precision or "fp16").strip().lower()
        self.use_int8 = prec == "int8" and self.device.startswith("cuda")
        self.use_half = (prec in {"fp16", "float16", "half"} or self.use_int8) and self.device.startswith("cuda")
        self.imgsz = int(imgsz)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_det = int(max_det)
        self.class_names = class_names or {0: "fire", 1: "smoke"}

        t0 = time.perf_counter()
        self.model = YOLO(str(self.weights_path))
        if self.use_int8:
            from semantic_verifier.models.int8_quant import quantize_module_int8_weight_only

            dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            self.model.predict(
                source=dummy,
                imgsz=self.imgsz,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                max_det=self.max_det,
                device=self.device,
                quantize="fp16",
                verbose=False,
            )
            quantize_module_int8_weight_only(self.model.predictor.model.model)
        self.load_time_ms = (time.perf_counter() - t0) * 1000.0

    @torch.inference_mode()
    def predict(self, image_bgr: np.ndarray) -> tuple[list[DetectorPrediction], float]:
        """Run R3-E6 on a single BGR image and return detections + latency (ms)."""
        predict_kwargs: dict[str, Any] = {
            "source": image_bgr,
            "imgsz": self.imgsz,
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "max_det": self.max_det,
            "device": self.device,
            "verbose": False,
        }
        if self.use_half:
            predict_kwargs["quantize"] = "fp16"

        t0 = time.perf_counter()
        results = self.model.predict(**predict_kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections: list[DetectorPrediction] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy_list = boxes.xyxy.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()
            for (x1, y1, x2, y2), conf, cls_val in zip(xyxy_list, conf_list, cls_list):
                cls_id = int(cls_val)
                cls_name = self.class_names.get(cls_id, str(self.model.names.get(cls_id, cls_id)))
                detections.append(
                    DetectorPrediction(
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        confidence=float(conf),
                        class_id=cls_id,
                        class_name=cls_name,
                    )
                )
        return detections, elapsed_ms
