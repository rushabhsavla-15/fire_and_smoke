"""Evaluate FP16 Two-Stage Pipeline (R3-E6 + SigLIP 2 V3) on 2_stage/val LabelMe dataset."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_verifier.inference.verification_pipeline import TwoStageVerificationPipeline

CLASS_TO_ID = {"fire": 0, "smoke": 1}


def compute_iou(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0.0 else 0.0


def load_labelme_gt(json_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Parse LabelMe polygon/box shapes into [(class_id, x1, y1, x2, y2), ...]."""
    if not json_path.is_file():
        return []
    data = json.loads(json_path.read_text(encoding="utf-8"))
    gts: list[tuple[int, float, float, float, float]] = []
    for shape in data.get("shapes", []):
        label = str(shape.get("label", "")).strip().lower()
        if label not in CLASS_TO_ID:
            continue
        pts = shape.get("points", [])
        if not pts:
            continue
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        if x2 > x1 and y2 > y1:
            gts.append((CLASS_TO_ID[label], x1, y1, x2, y2))
    return gts


def compute_ap(recalls: list[float], precisions: list[float]) -> float:
    """Compute VOC-style all-point interpolated Average Precision."""
    if not recalls:
        return 0.0
    mrec = np.concatenate(([0.0], np.asarray(recalls, dtype=np.float64), [1.0]))
    mpre = np.concatenate(([0.0], np.asarray(precisions, dtype=np.float64), [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_predictions(
    image_records: list[dict[str, Any]],
    use_accepted_only: bool,
    iou_thr: float = 0.50,
) -> dict[str, Any]:
    tp = {"fire": 0, "smoke": 0}
    fp = {"fire": 0, "smoke": 0}
    gt_cnt = {"fire": 0, "smoke": 0}

    bg_images = 0
    bg_fp_images = 0
    total_candidates = 0
    total_accepted = 0

    # For AP@50 computation per class: list of (confidence, is_tp)
    ap_entries: dict[str, list[tuple[float, int]]] = {"fire": [], "smoke": []}

    for rec in image_records:
        gts = rec["gts"]
        for gc, *_ in gts:
            gt_cnt["fire" if gc == 0 else "smoke"] += 1

        preds = rec["accepted_preds"] if use_accepted_only else rec["all_preds"]
        total_candidates += len(rec["all_preds"])
        total_accepted += len(preds)

        if len(gts) == 0:
            bg_images += 1
            if len(preds) > 0:
                bg_fp_images += 1

        preds_sorted = sorted(preds, key=lambda d: d["detector_confidence"], reverse=True)
        matched_gt: set[int] = set()

        for d in preds_sorted:
            cls_name = d["final_class"] if use_accepted_only else d["detector_class"]
            if cls_name not in CLASS_TO_ID:
                continue
            cls_id = CLASS_TO_ID[cls_name]
            x1, y1, x2, y2 = d["bbox_xyxy"]
            best_iou = 0.0
            best_idx = -1
            for idx, (gc, gx1, gy1, gx2, gy2) in enumerate(gts):
                if idx in matched_gt or gc != cls_id:
                    continue
                v = compute_iou((x1, y1, x2, y2), (gx1, gy1, gx2, gy2))
                if v > best_iou:
                    best_iou = v
                    best_idx = idx
            if best_iou >= iou_thr:
                matched_gt.add(best_idx)
                tp[cls_name] += 1
                ap_entries[cls_name].append((float(d["detector_confidence"]), 1))
            else:
                fp[cls_name] += 1
                ap_entries[cls_name].append((float(d["detector_confidence"]), 0))

    def metrics_for(c: str) -> dict[str, Any]:
        t, f, g = tp[c], fp[c], gt_cnt[c]
        fn = max(0, g - t)
        p = t / (t + f) if (t + f) > 0 else 0.0
        r = t / g if g > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

        entries = sorted(ap_entries[c], key=lambda x: x[0], reverse=True)
        cum_tp = 0
        cum_fp = 0
        recs: list[float] = []
        precs: list[float] = []
        for _, is_tp in entries:
            if is_tp:
                cum_tp += 1
            else:
                cum_fp += 1
            recs.append(cum_tp / g if g > 0 else 0.0)
            precs.append(cum_tp / (cum_tp + cum_fp))
        ap50 = compute_ap(recs, precs) if g > 0 else 0.0

        return {
            "gt": g,
            "tp": t,
            "fp": f,
            "fn": fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "ap50": round(ap50, 4),
        }

    fm = metrics_for("fire")
    sm = metrics_for("smoke")
    tot_tp = tp["fire"] + tp["smoke"]
    tot_fp = fp["fire"] + fp["smoke"]
    tot_gt = gt_cnt["fire"] + gt_cnt["smoke"]
    tot_fn = max(0, tot_gt - tot_tp)
    ov_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    ov_r = tot_tp / tot_gt if tot_gt > 0 else 0.0
    ov_f1 = (2 * ov_p * ov_r / (ov_p + ov_r)) if (ov_p + ov_r) > 0 else 0.0
    map50 = (fm["ap50"] + sm["ap50"]) / 2.0

    return {
        "fire": fm,
        "smoke": sm,
        "overall": {
            "gt": tot_gt,
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "precision": round(ov_p, 4),
            "recall": round(ov_r, 4),
            "f1": round(ov_f1, 4),
            "map50": round(map50, 4),
        },
        "empty_frames": bg_images,
        "empty_frames_with_fp": bg_fp_images,
        "empty_frame_fpr": round(bg_fp_images / bg_images, 4) if bg_images > 0 else 0.0,
        "total_candidates": total_candidates,
        "total_accepted": total_accepted,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--val-dir", default=str(ROOT / "val"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "verifier_config_v3.yaml"))
    parser.add_argument("--out", default=str(ROOT / "results" / "val_evaluation_fp16" / "val_report_fp16.json"))
    args = parser.parse_args()

    val_dir = Path(args.val_dir)
    pipeline = TwoStageVerificationPipeline(args.config, verifier_enabled=True)

    image_paths = sorted(
        p for p in val_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {val_dir}")

    image_records: list[dict[str, Any]] = []
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    det_times: list[float] = []
    ver_times: list[float] = []
    tot_times: list[float] = []
    rej_cat_counts: Counter[str] = Counter()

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
            for r in out.rejected:
                rej_cat_counts[r.verifier_category or "unknown"] += 1

            rec = {
                "image": str(img_path),
                "video": img_path.parent.name,
                "gts": gts,
                "all_preds": all_preds,
                "accepted_preds": accepted_preds,
            }
            image_records.append(rec)
            by_video[img_path.parent.name].append(rec)

    wall_sec = time.perf_counter() - t_wall0

    sys_a = evaluate_predictions(image_records, use_accepted_only=False)
    sys_b = evaluate_predictions(image_records, use_accepted_only=True)

    fp_rejected = sys_a["overall"]["fp"] - sys_b["overall"]["fp"]
    fp_red_pct = (fp_rejected / sys_a["overall"]["fp"] * 100.0) if sys_a["overall"]["fp"] > 0 else 0.0
    fire_ret = (sys_b["fire"]["tp"] / sys_a["fire"]["tp"] * 100.0) if sys_a["fire"]["tp"] > 0 else 0.0
    smoke_ret = (sys_b["smoke"]["tp"] / sys_a["smoke"]["tp"] * 100.0) if sys_a["smoke"]["tp"] > 0 else 0.0

    per_video = {}
    for vname in sorted(by_video.keys()):
        va = evaluate_predictions(by_video[vname], use_accepted_only=False)
        vb = evaluate_predictions(by_video[vname], use_accepted_only=True)
        per_video[vname] = {
            "frames": len(by_video[vname]),
            "system_a_r3e6_only": va,
            "system_b_r3e6_plus_siglip2": vb,
        }

    det_arr = np.asarray(det_times, dtype=np.float64)
    tot_arr = np.asarray(tot_times, dtype=np.float64)
    ver_det_arr = np.asarray(
        [v for v, r in zip(ver_times, image_records) if r["all_preds"]],
        dtype=np.float64,
    )

    report = {
        "dataset": str(val_dir),
        "config": str(args.config),
        "precision": {
            "detector_use_half": pipeline.detector.use_half,
            "verifier_dtype": str(pipeline.siglip_bundle.dtype) if pipeline.siglip_bundle else None,
        },
        "images_evaluated": len(image_records),
        "wall_time_sec": round(wall_sec, 2),
        "throughput_fps": round(len(image_records) / wall_sec, 2) if wall_sec > 0 else 0.0,
        "system_a_r3e6_only": sys_a,
        "system_b_r3e6_plus_siglip2": sys_b,
        "comparison": {
            "total_candidates": sys_a["total_candidates"],
            "total_accepted": sys_b["total_accepted"],
            "total_rejected": sys_a["total_candidates"] - sys_b["total_accepted"],
            "false_positives_rejected": fp_rejected,
            "false_positive_reduction_pct": round(fp_red_pct, 2),
            "genuine_fire_retained_pct": round(fire_ret, 2),
            "genuine_smoke_retained_pct": round(smoke_ret, 2),
            "fire_recall_loss_pct": round(100.0 - fire_ret, 2),
            "smoke_recall_loss_pct": round(100.0 - smoke_ret, 2),
        },
        "per_video": per_video,
        "rejected_by_semantic_category": dict(rej_cat_counts.most_common()),
        "latency_ms": {
            "mean_detector_ms": round(float(det_arr.mean()), 2),
            "p95_detector_ms": round(float(np.percentile(det_arr, 95)), 2),
            "mean_verifier_ms_all_frames": round(float(np.mean(ver_times)), 2),
            "mean_verifier_ms_frames_with_dets": round(float(ver_det_arr.mean()), 2) if ver_det_arr.size else 0.0,
            "mean_total_ms": round(float(tot_arr.mean()), 2),
            "p95_total_ms": round(float(np.percentile(tot_arr, 95)), 2),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
