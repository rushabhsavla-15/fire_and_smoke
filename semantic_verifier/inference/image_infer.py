"""CLI for still-image two-stage Fire & Smoke detection + SigLIP 2 semantic verification."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_verifier.inference.verification_pipeline import (
    TwoStageVerificationPipeline,
    draw_verification_overlay,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(source: Path, recursive: bool = False) -> list[Path]:
    if source.is_file():
        return [source] if source.suffix.lower() in IMAGE_EXTS else []
    if source.is_dir():
        it = source.rglob("*") if recursive else source.glob("*")
        return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Source not found: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage R3-E6 + SigLIP 2 image inference")
    parser.add_argument("--source", required=True, help="Input image file or directory")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "verifier_config_v3.yaml"),
        help="Path to verifier config YAML (defaults to V3)",
    )
    parser.add_argument(
        "--mode",
        choices=["verifier", "detector-only"],
        default="verifier",
        help="Operating mode: 'verifier' (Mode B) or 'detector-only' (Mode A)",
    )
    parser.add_argument(
        "--conf",
        "--conf-threshold",
        dest="conf_threshold",
        type=float,
        default=None,
        help="Detector confidence threshold override (e.g. 0.35)",
    )
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "image_inference"))
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--no-vis", action="store_true")
    parser.add_argument("--no-rejected-crops", action="store_true")
    args = parser.parse_args()

    images = collect_images(Path(args.source), recursive=args.recursive)
    if not images:
        raise FileNotFoundError(f"No images found at {args.source}")

    verifier_enabled = args.mode == "verifier"
    pipeline = TwoStageVerificationPipeline(
        args.config,
        verifier_enabled=verifier_enabled,
        conf_threshold=args.conf_threshold,
    )

    out_dir = Path(args.output_dir)
    vis_dir = out_dir / "annotated"
    json_dir = out_dir / "json"
    rej_dir = out_dir / "rejected_crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_rejected_crops and verifier_enabled:
        rej_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = []
    tot_cand = 0
    tot_acc = 0
    tot_rej = 0

    for idx, img_path in enumerate(images):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        out = pipeline.process_frame(img_bgr)
        tot_cand += len(out.records)
        tot_acc += len(out.accepted)
        tot_rej += len(out.rejected)

        stem = f"{idx:05d}_{img_path.stem}"
        payload = out.to_dict()
        payload["source_path"] = str(img_path)
        (json_dir / f"{stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if not args.no_vis:
            vis = draw_verification_overlay(img_bgr, out, show_rejected=True)
            cv2.imwrite(str(vis_dir / f"{stem}.jpg"), vis)

        if not args.no_rejected_crops and verifier_enabled:
            for r_idx, rec in enumerate(out.rejected):
                if rec.crop_xyxy is not None:
                    cx1, cy1, cx2, cy2 = rec.crop_xyxy
                    crop = img_bgr[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        cv2.imwrite(
                            str(rej_dir / f"{stem}_det{r_idx}_{rec.detector_class}_as_{rec.verifier_category}.jpg"),
                            crop,
                        )

        for rec in out.records:
            csv_rows.append(
                {
                    "image": str(img_path),
                    "mode": out.mode,
                    "detector_class": rec.detector_class,
                    "detector_confidence": rec.detector_confidence,
                    "bbox_xyxy": rec.bbox_xyxy,
                    "verifier_category": rec.verifier_category,
                    "verifier_score": rec.verifier_score,
                    "highest_negative_category": rec.highest_negative_category,
                    "highest_negative_score": rec.highest_negative_score,
                    "margin": rec.margin,
                    "final_class": rec.final_class,
                    "decision": rec.decision,
                    "reason": rec.reason,
                }
            )

    csv_path = out_dir / "decisions.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    summary = {
        "images_processed": len(images),
        "mode": "detector_plus_verifier" if verifier_enabled else "detector_only",
        "total_candidates": tot_cand,
        "accepted": tot_acc,
        "rejected": tot_rej,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Image inference complete:", json.dumps(summary, indent=2))
    print("Outputs written to:", out_dir)


if __name__ == "__main__":
    main()
