"""Pretrained Google SigLIP 2 Base loader with GPU FP16 / CPU FP32 support."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import AutoModel, AutoProcessor


DEFAULT_SIGLIP2_MODEL_ID = "google/siglip2-base-patch16-224"


@dataclass
class SigLIP2Bundle:
    """Loaded SigLIP 2 model, processor, and runtime metadata."""

    model_id: str
    model: AutoModel
    processor: AutoProcessor
    device: str
    dtype: torch.dtype
    load_time_ms: float


def load_siglip2_model(
    model_id: str = DEFAULT_SIGLIP2_MODEL_ID,
    device: str = "auto",
    precision: str = "fp16",
) -> SigLIP2Bundle:
    """Load pretrained SigLIP 2 once with safe GPU FP16 / CPU FP32 fallback."""
    dev = (device or "auto").strip().lower()
    if dev == "auto":
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif dev.startswith("cuda") and not torch.cuda.is_available():
        dev = "cpu"

    prec = precision.strip().lower()
    use_int8 = prec == "int8" and dev.startswith("cuda")
    use_fp16 = (prec in {"fp16", "float16", "half"} or use_int8) and dev.startswith("cuda")
    dtype = torch.float16 if use_fp16 else torch.float32

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=dtype)
    model = model.to(dev).eval()
    if use_int8:
        from semantic_verifier.models.int8_quant import quantize_module_int8_weight_only

        quantize_module_int8_weight_only(model)
    load_time_ms = (time.perf_counter() - t0) * 1000.0

    return SigLIP2Bundle(
        model_id=model_id,
        model=model,
        processor=processor,
        device=dev,
        dtype=dtype,
        load_time_ms=load_time_ms,
    )
