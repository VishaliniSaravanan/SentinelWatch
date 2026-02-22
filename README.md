# SentinelWatch

Satellite change detection using Sentinel-2 imagery. Upload a before/after image pair and get a spatial change map with automatic cloud masking.

Built as part of a remote sensing research project using a Siamese Vision Transformer architecture.

---

## What it does

- Detects clouds using brightness and saturation analysis on RGB satellite images
- Compares two temporal images patch-by-patch using ViT encodings
- Projects patch-level differences back to a full-resolution 2D confidence map
- Toggleable cloud masking so you can see its impact on change detection results
- Shows pixel-level stats — changed pixels, cloud percentage, min/max/mean confidence

---

## Project Structure

```
SentinelWatch/
├── app.py                  # Gradio interface
├── models/
│   ├── change_detector.py  # Siamese ViT change detection
│   └── cloud_detector.py   # Brightness/saturation cloud detection
├── utils/
│   ├── preprocessing.py    # Normalisation and cloud masking
│   ├── visualization.py    # Overlay generation
│   ├── evaluation.py       # IoU, F1, accuracy metrics
│   └── metrics.py          # Change statistics and comparison
├── examples/               # Sample image pairs (populated via download_oscd.py)
├── download_oscd.py        # OSCD dataset downloader
├── requirements.txt
└── .gitignore
```

---

## Setup

```bash
git clone https://github.com/VishaliniSaravanan/SentinelWatch
cd SentinelWatch
pip install -r requirements.txt
```

Optional — download OSCD Sentinel-2 example pairs:
```bash
python download_oscd.py
```

Run locally:
```bash
python app.py
```

---

## Dataset

Uses the [OSCD RGB dataset](https://huggingface.co/datasets/blanchon/OSCD_RGB) — Onera Satellite Change Detection, multi-temporal Sentinel-2 RGB image pairs with ground truth change masks.

---

## Stack

- Gradio
- HuggingFace Transformers — `google/vit-base-patch16-224`
- PyTorch
- OpenCV

---

## Live Demo

[SentinelWatch on HuggingFace Spaces](https://huggingface.co/spaces/VishaliniS456/SentinelWatch)

