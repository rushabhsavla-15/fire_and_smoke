"""CLI for video two-stage Fire & Smoke detection + SigLIP 2 semantic verification."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_verifier.inference.verification_pipeline import (
    TwoStageVerificationPipeline,
    draw_verification_overlay,
)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv"}


def collect_videos(source: Path, recursive: bool = False) -> list[Path]:
    if source.is_file():
        return [source] if source.suffix.lower() in VIDEO_EXTS else []
    if source.is_dir():
        it = source.rglob("*") if recursive else source.glob("*")
        return sorted(p for p in it if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    raise FileNotFoundError(f"Source not found: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage R3-E6 + SigLIP 2 video inference")
    parser.add_argument("--source", required=True, help="Input video file or directory")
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
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "video_inference"))
    parser.add_argument("--frame-stride", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max processed frames per video")
    parser.add_argument("--no-vis", action="store_true")
    parser.add_argument("--no-json", action="store_true", help="Skip writing per-frame JSON files to save disk space")
    parser.add_argument("--compact-json", action="store_true", help="Write minified JSON without indentation")
    parser.add_argument("--save-rejected-crops", action="store_true")
    args = parser.parse_args()

    videos = collect_videos(Path(args.source))
    if not videos:
        raise FileNotFoundError(f"No videos found at {args.source}")

    verifier_enabled = args.mode == "verifier"
    pipeline = TwoStageVerificationPipeline(
        args.config,
        verifier_enabled=verifier_enabled,
        conf_threshold=args.conf_threshold,
    )

    out_dir = Path(args.output_dir)
    vid_out_dir = out_dir / "videos"
    json_dir = out_dir / "json"
    rej_dir = out_dir / "rejected_crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_vis:
        vid_out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_json:
        json_dir.mkdir(parents=True, exist_ok=True)
    if args.save_rejected_crops and verifier_enabled:
        rej_dir.mkdir(parents=True, exist_ok=True)

    csv_fields = [
        "video",
        "frame_index",
        "timestamp_sec",
        "detector_class",
        "detector_confidence",
        "verifier_category",
        "verifier_score",
        "final_class",
        "decision",
        "reason",
    ]
    json_kwargs = {"separators": (",", ":")} if args.compact_json else {"indent": 2}
    summary_list = []

    with torch.inference_mode():
        for vpath in videos:
            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                print(f"Warning: could not open video {vpath}")
                continue

            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            stride = max(1, args.frame_stride)

            writer = None
            if not args.no_vis:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                out_fps = max(1.0, fps / stride)
                writer = cv2.VideoWriter(str(vid_out_dir / f"{vpath.stem}_verified.mp4"), fourcc, out_fps, (width, height))

            csv_path = out_dir / f"{vpath.stem}_decisions.csv"
            csv_file = csv_path.open("w", newline="", encoding="utf-8")
            csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
            csv_writer.writeheader()
            has_csv_rows = False

            frame_idx = 0
            processed = 0
            tot_cand = 0
            tot_acc = 0
            tot_rej = 0
            frame_records = []

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % stride == 0:
                    if args.max_frames is not None and processed >= args.max_frames:
                        break
                    timestamp_sec = frame_idx / fps
                    out = pipeline.process_frame(frame)
                    processed += 1
                    tot_cand += len(out.records)
                    tot_acc += len(out.accepted)
                    tot_rej += len(out.rejected)

                    if not args.no_json:
                        fdict = out.to_dict()
                        fdict["frame_index"] = frame_idx
                        fdict["timestamp_sec"] = round(timestamp_sec, 3)
                        frame_records.append(fdict)

                    if writer is not None:
                        vis = draw_verification_overlay(frame, out, show_rejected=True)
                        writer.write(vis)

                    if args.save_rejected_crops and verifier_enabled:
                        for r_idx, rec in enumerate(out.rejected):
                            if rec.crop_xyxy is not None:
                                cx1, cy1, cx2, cy2 = rec.crop_xyxy
                                crop = frame[cy1:cy2, cx1:cx2]
                                if crop.size > 0:
                                    cv2.imwrite(
                                        str(rej_dir / f"{vpath.stem}_f{frame_idx:06d}_d{r_idx}_{rec.verifier_category}.jpg"),
                                        crop,
                                    )

                    for rec in out.records:
                        has_csv_rows = True
                        csv_writer.writerow(
                            {
                                "video": vpath.name,
                                "frame_index": frame_idx,
                                "timestamp_sec": round(timestamp_sec, 3),
                                "detector_class": rec.detector_class,
                                "detector_confidence": rec.detector_confidence,
                                "verifier_category": rec.verifier_category,
                                "verifier_score": rec.verifier_score,
                                "final_class": rec.final_class,
                                "decision": rec.decision,
                                "reason": rec.reason,
                            }
                        )
                frame_idx += 1

            cap.release()
            if writer is not None:
                writer.release()
            csv_file.close()
            if not has_csv_rows:
                csv_path.unlink(missing_ok=True)

            v_summary = {
                "video": str(vpath),
                "mode": "detector_plus_verifier" if verifier_enabled else "detector_only",
                "frames_processed": processed,
                "total_candidates": tot_cand,
                "accepted": tot_acc,
                "rejected": tot_rej,
            }
            summary_list.append(v_summary)
            if not args.no_json:
                (json_dir / f"{vpath.stem}.json").write_text(
                    json.dumps({"summary": v_summary, "frames": frame_records}, **json_kwargs),
                    encoding="utf-8",
                )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print("Processed video:", json.dumps(v_summary))

    (out_dir / "summary.json").write_text(json.dumps(summary_list, **json_kwargs), encoding="utf-8")


if __name__ == "__main__":
    main()
