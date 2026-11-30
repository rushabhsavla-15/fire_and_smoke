# Two-Stage Fire & Smoke Detection (R3-E6 YOLOv8s + Google SigLIP 2 Base V3)

A production-optimized **two-stage zero-shot Fire & Smoke detection and false-positive rejection pipeline**. It pairs a frozen **R3-E6 YOLOv8s** object detector (Stage 1) with pretrained **Google SigLIP 2 Base** (`google/siglip2-base-patch16-224`) semantic verification (Stage 2), running end-to-end in **FP16** on CUDA GPUs.

---

## Architecture Overview

```text
Input Image / Video Frame
  │
  ▼
[Stage 1: Frozen YOLOv8s R3-E6 Detector (FP16 on CUDA)]
  │  - imgsz: 768 | conf: 0.25 | iou: 0.60 | max_det: 300
  ▼
Candidate Bounding Boxes (fire / smoke)
  │
  ▼
[Two-View Crop Extraction]
  ├── View 1: Tight Crop (1.0x bbox)
  └── View 2: Context Crop (1.5x bbox)
  │
  ▼
[Stage 2: Google SigLIP 2 Base V3 (FP16 on CUDA)]
  │  - Single batched vision forward pass across tight + context crops
  │  - Pre-encoded text embeddings (30 semantic categories, 137 prompts)
  │  - Logit blending: 80% Tight + 20% Context | top2_mean aggregation
  ▼
[Calibrated Threshold & Margin Policy]
  ├── Allowlist: fire, fire_burning_material, smoke, dense_smoke, light_smoke
  ├── Fire:  score >= -7.2334  AND  margin >= -3.9602
  ├── Smoke: score >= -6.0982  AND  margin >= -3.9602
  ├── Floor: max_score >= -8.5032
  │
  ├── PASS ──► ACCEPT (fire / smoke)
  └── FAIL ──► REJECT (background / semantic distractor)
```

---

## Model Weights

### 1. Stage 1 Detector (`R3-E6 YOLOv8s`) — Google Drive

Download `fire_smoke_r3_e6_final.pt` (86 MB) from Google Drive and place it inside `weights/`:

- **Google Drive Folder:** [Download R3-E6 Weight](https://drive.google.com/drive/folders/176J8X3KiuuZH6sK9KARJUfC8KPf2UWHJ?usp=sharing)
- **Expected path:** `weights/fire_smoke_r3_e6_final.pt`
- **Verified SHA256:** `49dc0464d99a6c250cf3c3e305d4149c3d4ce3ee354d9d7a5ae1cb8c53a22183`

### 2. Stage 2 Verifier (`google/siglip2-base-patch16-224`) — Hugging Face

You do **not** need to download SigLIP 2 from Google Drive. Either let the pipeline download it automatically from Hugging Face on first run, or pre-download it directly into `weights/siglip2-base-patch16-224/` inside the project:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('google/siglip2-base-patch16-224', local_dir='weights/siglip2-base-patch16-224')"
```

Or via Hugging Face CLI:

```bash
hf download google/siglip2-base-patch16-224 --local-dir weights/siglip2-base-patch16-224
```

Expected `weights/` layout:

```text
fire_and_smoke/
├── weights/
│   ├── fire_smoke_r3_e6_final.pt        # Stage 1 R3-E6 YOLOv8s weights (from Google Drive)
│   └── siglip2-base-patch16-224/        # Optional local Stage 2 weights (or auto-cached by HF)
│       ├── config.json
│       ├── model.safetensors
│       ├── preprocessor_config.json
│       ├── special_tokens_map.json
│       ├── tokenizer_config.json
│       └── tokenizer.json
```

> If `weights/siglip2-base-patch16-224/` exists, it is loaded locally; otherwise `google/siglip2-base-patch16-224` is loaded from Hugging Face Hub / `~/.cache/huggingface/hub`.

---

## Repository Structure

```text
.
├── configs/
│   ├── verifier_config_v3.yaml          # Final V3 FP16 pipeline & threshold configuration
│   └── semantic_categories_v3.yaml      # 30 positive/negative semantic categories & prompts
├── semantic_verifier/
│   ├── models/
│   │   ├── detector_loader.py           # R3-E6 YOLOv8s loader (FP32 / FP16 / INT8)
│   │   ├── siglip2_loader.py            # SigLIP 2 loader (FP32 / FP16 / INT8)
│   │   ├── semantic_recognizer.py       # Cached text embeddings & decision policy
│   │   └── int8_quant.py                # Pure-PyTorch W8A16 INT8 weight-only helpers
│   ├── preprocessing/
│   │   └── crop_extractor.py            # Multi-view bounding-box crop extractor
│   ├── inference/
│   │   ├── verification_pipeline.py     # Unified two-stage pipeline & overlay drawing
│   │   ├── image_infer.py               # CLI for image / folder inference
│   │   └── video_infer.py               # CLI for video / folder inference
│   └── evaluation/
│       ├── evaluate_val.py              # Full validation metrics on LabelMe datasets
│       └── compare_precisions.py        # FP32 vs FP16 precision benchmark script
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

Python 3.10+ with CUDA-enabled PyTorch is recommended.

```bash
git clone -b finalise https://github.com/Rushabh-Savla/fire_and_smoke.git
cd fire_and_smoke

python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Install the CUDA build of PyTorch matching your GPU driver if not already installed.)*

---

## Running Inference (FP16 Default)

### 1. Video Inference

Run on a single video or an entire directory of videos (`.mp4`, `.avi`, `.mov`, `.mkv`, etc.):

```bash
python semantic_verifier/inference/video_infer.py \
  --source /path/to/videos_or_video.mp4 \
  --config configs/verifier_config_v3.yaml \
  --mode verifier \
  --compact-json \
  --output-dir results/video_inference_v3
```

Useful options:
- `--frame-stride 2` — process every 2nd frame for faster throughput
- `--conf 0.35` — override Stage 1 detector confidence threshold
- `--mode detector-only` — run Stage 1 (R3-E6) only without SigLIP 2 verification
- `--save-rejected-crops` — save crops rejected by SigLIP 2
- `--no-vis` — skip rendering annotated output `.mp4` videos (saves disk space)
- `--no-json` — skip writing per-frame JSON files (keeps CSV + `summary.json`)

### 2. Image Inference

Run on a single image or directory of images:

```bash
python semantic_verifier/inference/image_infer.py \
  --source /path/to/images_or_image.jpg \
  --config configs/verifier_config_v3.yaml \
  --mode verifier \
  --output-dir results/image_inference_v3
```

---

## Validation & Precision Benchmark (`val`, 1,050 Images / 1,220 GT Objects)

Reproduce validation metrics on a LabelMe-annotated dataset (`--val-dir`):

```bash
python semantic_verifier/evaluation/evaluate_val.py \
  --val-dir /path/to/val \
  --config configs/verifier_config_v3.yaml
```

Compare **FP32** vs **FP16**:

```bash
python semantic_verifier/evaluation/compare_precisions.py \
  --val-dir /path/to/val \
  --config configs/verifier_config_v3.yaml
```

### Observed Results on `val` (NVIDIA RTX 6000 Ada, R3-E6 + SigLIP 2 V3)

| Metric | FP32 | FP16 (Default) | INT8 (W8A16) |
|---|---:|---:|---:|
| **Peak GPU VRAM** | 1,599.42 MB | **817.99 MB** | **633.00 MB** |
| **End-to-End Throughput** | 34.76 FPS | **39.26 FPS** | 34.30 FPS |
| **Mean Total Latency** | 17.34 ms | **14.11 ms** | 17.86 ms |
| **Fire Precision / Recall / F1** | 42.83% / 62.94% / 50.97% | 42.29% / 61.86% / 50.24% | 41.37% / 61.08% / 49.33% |
| **Smoke Precision / Recall / F1** | 24.12% / 20.50% / 22.16% | 23.81% / 20.00% / 21.74% | 24.16% / 18.00% / 20.63% |
| **Overall Precision / Recall / F1** | 40.92% / 55.98% / 47.28% | 40.42% / 55.00% / 46.60% | 39.82% / 54.02% / 45.84% |
| **mAP@50** | 28.39% | 27.95% | 26.72% |
| **Empty-Frame FPR (16 frames)** | 6.25% (1/16) | 6.25% (1/16) | 6.25% (1/16) |

**FP16** is enabled by default in `configs/verifier_config_v3.yaml` (`precision: fp16` for both `detector` and `verifier`), reducing peak VRAM by **48.9%** and improving throughput by **12.9%** with **96.54%** decision agreement against FP32.
