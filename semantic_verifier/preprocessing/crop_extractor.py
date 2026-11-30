"""Context-preserving bounding box crop extraction for SigLIP 2 verification."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class ExtractedCrop:
    """Candidate crop and its geometry metadata."""

    image_rgb: Image.Image
    crop_xyxy: tuple[int, int, int, int]
    orig_xyxy: tuple[float, float, float, float]
    expansion_factor: float
    valid: bool


def pad_to_square_rgb(pil_img: Image.Image, fill_color: tuple[int, int, int] = (114, 114, 114)) -> Image.Image:
    """Pad an RGB PIL image to a square while preserving aspect ratio."""
    w, h = pil_img.size
    if w == h:
        return pil_img
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill_color)
    offset_x = (side - w) // 2
    offset_y = (side - h) // 2
    canvas.paste(pil_img, (offset_x, offset_y))
    return canvas


def extract_candidate_crop(
    image_bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    expansion_factor: float = 1.4,
    min_crop_size_px: int = 16,
    preserve_aspect_ratio: bool = True,
) -> ExtractedCrop:
    """Extract an expanded, boundary-clipped RGB crop around a detection bbox."""
    img_h, img_w = image_bgr.shape[:2]

    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    exp_w = bw * expansion_factor
    exp_h = bh * expansion_factor

    cx1 = max(0, int(round(cx - 0.5 * exp_w)))
    cy1 = max(0, int(round(cy - 0.5 * exp_h)))
    cx2 = min(img_w, int(round(cx + 0.5 * exp_w)))
    cy2 = min(img_h, int(round(cy + 0.5 * exp_h)))

    if (cx2 - cx1) < min_crop_size_px or (cy2 - cy1) < min_crop_size_px:
        # Expand minimally around center to satisfy min_crop_size_px if possible
        half = min_crop_size_px // 2
        cx1 = max(0, min(img_w - min_crop_size_px, int(round(cx)) - half))
        cy1 = max(0, min(img_h - min_crop_size_px, int(round(cy)) - half))
        cx2 = min(img_w, cx1 + min_crop_size_px)
        cy2 = min(img_h, cy1 + min_crop_size_px)

    if cx2 <= cx1 or cy2 <= cy1:
        fallback = Image.new("RGB", (224, 224), (0, 0, 0))
        return ExtractedCrop(
            image_rgb=fallback,
            crop_xyxy=(0, 0, 0, 0),
            orig_xyxy=(x1, y1, x2, y2),
            expansion_factor=expansion_factor,
            valid=False,
        )

    crop_bgr = image_bgr[cy1:cy2, cx1:cx2]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)
    if preserve_aspect_ratio:
        pil_img = pad_to_square_rgb(pil_img)

    return ExtractedCrop(
        image_rgb=pil_img,
        crop_xyxy=(cx1, cy1, cx2, cy2),
        orig_xyxy=(x1, y1, x2, y2),
        expansion_factor=expansion_factor,
        valid=True,
    )
