# Explainable Deep Learning-Based Industrial Image Defect Detection and Anomaly Localization System

An end-to-end, unsupervised industrial surface inspection system built with PyTorch, pretrained ResNet18, a PatchCore-inspired memory bank pipeline, and an interactive Streamlit dashboard.

---

## 1. Project Overview

In modern manufacturing, manual visual inspection is slow, inconsistent, and expensive. Moreover, defective samples are rare in production, making supervised classification difficult. This project solves that problem using **unsupervised anomaly detection**: the model learns what a **normal** product looks like using only defect-free images, and then detects and localizes any unexpected deviations (cracks, scratches, contamination, missing parts) on unseen test images.

## 2. Problem Statement & Objectives

- **Problem**: Industrial defects vary widely in shape, size, and appearance, and labeled defect datasets are scarce during production setup.
- **Objectives**:
  - Detect whether an industrial product image is **Normal** or **Anomalous** without training on defective examples.
  - Localize defective regions at the pixel level using explainable **anomaly heatmaps** and **binary defect masks**.
  - Evaluate performance rigorously at both **image level** and **pixel level** using ground-truth masks.
  - Provide a clean, hardware-efficient **Streamlit inspection dashboard** optimized for an 8GB VRAM laptop GPU (with automatic CPU fallback).

## 3. Dataset Description (MVTec AD)

This project uses the **MVTec Anomaly Detection (MVTec AD)** dataset, located at:

```text
datasets/mvtec_anomaly_detection/
└── bottle/                   # Default demonstration category (currently extracted)
    ├── train/
    │   └── good/             # 209 normal training images
    ├── test/
    │   ├── good/             # 20 normal test images
    │   ├── broken_large/     # 20 defective images
    │   ├── broken_small/     # 22 defective images
    │   └── contamination/    # 21 defective images
    └── ground_truth/
        ├── broken_large/     # 20 pixel-level binary masks (*_mask.png)
        ├── broken_small/     # 22 pixel-level binary masks (*_mask.png)
        └── contamination/    # 21 pixel-level binary masks (*_mask.png)
```

> **Adding More Categories**: The system supports all 15 MVTec AD categories (`bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper`). Simply extract any additional category folder into `datasets/mvtec_anomaly_detection/` and it will automatically appear in the dashboard.

## 4. Architecture: ResNet18 + PatchCore-Inspired Pipeline

> **Note**: This is a **PatchCore-inspired** implementation using **ResNet18** as a lightweight backbone (tuned for 8GB VRAM), rather than an exact reproduction of the original WideResNet50-2 paper.

```text
Input Image (RGB)
  → ImageNet Preprocessing (Resize 224×224, Normalize)
  → Frozen Pretrained ResNet18 (layer2 + layer3)
  → Spatial Feature Alignment (Bilinear Upsample layer3 + Concatenate → 384-D)
  → Spatial Patch Embeddings (28×28 = 784 patches per image)
  → Normal Memory Bank (built from train/good only)
  → Greedy k-Center Coreset Sampling (compresses bank to 10%)
  → Nearest-Neighbor Euclidean Distance Search
  → Image Anomaly Score (max patch distance) & Upsampled Anomaly Heatmap
  → Calibrated Thresholding → Normal / Anomalous + Binary Defect Mask
```

- **ResNet18 (Transfer Learning)**: Pretrained on ImageNet (`IMAGENET1K_V1`). Weights are frozen (`requires_grad=False`, `eval()` mode) — ResNet18 is **never** trained from scratch. Intermediate `layer2` and `layer3` preserve spatial geometry and capture mid-level textures and structures.
- **PatchCore Memory Bank & Coreset Sampling**: Instead of classifying images with a neural network head, normal patch embeddings are stored in a reference memory bank and compressed via greedy k-center coreset sampling so nearest-neighbor search stays fast and fits comfortably in 8GB VRAM.

## 5. Project Structure

```text
industrial-defect-detection/
├── app/
│   ├── __init__.py
│   └── streamlit_app.py       # Industrial SaaS inspection dashboard
├── datasets/
│   └── mvtec_anomaly_detection/
├── models/                    # Saved memory banks (e.g., bottle_patchcore.pt)
├── notebooks/
│   └── 01_dataset_exploration.ipynb
├── results/                   # Evaluation JSON & defect localization panels
├── src/
│   ├── __init__.py
│   ├── config.py              # Paths & PatchCoreConfig hyperparameters
│   ├── dataset.py             # Lazy-loading MVTecDataset & category stats
│   ├── preprocessing.py       # RGB ImageNet & nearest-neighbor mask transforms
│   ├── feature_extractor.py   # Frozen ResNet18 layer2 + layer3 extractor
│   ├── memory_bank.py         # Coreset sampling, NN search, save/load
│   ├── patchcore.py           # PatchCoreDetector (fit, calibrate, predict)
│   ├── anomaly_detector.py    # High-level model loading & image inspection
│   ├── visualization.py       # Heatmaps, overlays, masks, ROC & CM plots
│   ├── evaluation.py          # Image-level & pixel-level test evaluation
│   └── utils.py               # CUDA/CPU device detection, seeding, memory cleanup
├── tests/
│   └── test_pipeline.py       # End-to-end verification script
├── test_gpu.py
├── requirements.txt
├── PROJECT_EXPLANATION.md     # Beginner-friendly study guide for viva/presentation
└── README.md
```

## 6. Setup & Installation (Windows PowerShell)

Activate the existing `.venv` virtual environment:

```powershell
cd c:\Users\Fawaz\Desktop\ML-project1\industrial-defect-detection
.\.venv\Scripts\Activate.ps1
```

If you need to install dependencies on a fresh environment:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify GPU / CUDA access:

```powershell
.\.venv\Scripts\python.exe test_gpu.py
```

## 7. How to Run

### Launch the Streamlit Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

### Run End-to-End Pipeline Test (Train + Save + Evaluate on Bottle)

```powershell
.\.venv\Scripts\python.exe tests\test_pipeline.py
```

This builds `models/bottle_patchcore.pt`, runs test-set evaluation, and saves metrics and visual panels to `results/bottle/`.

## 8. Evaluation Metrics Explained

Metrics are computed strictly on the **test** split (`test/good` and `test/<defect_type>`), never on training images.

| Scope | Metric | What It Measures |
| --- | --- | --- |
| **Image-Level** | **Image AUROC** | Overall ability to rank defective images higher than normal images across all thresholds. |
| **Image-Level** | **Precision / Recall / F1** | Classification accuracy at the calibrated anomaly threshold (using the confusion matrix). |
| **Pixel-Level** | **Pixel AUROC** | How accurately the upsampled anomaly heatmap ranks defective pixels higher than normal pixels. |
| **Pixel-Level** | **Pixel Precision / Recall / F1** | Overlap quality between the thresholded binary defect mask and the ground-truth mask. |

### Observed Results on `bottle` (224×224, 10% Coreset, ResNet18)

- **Image AUROC**: `1.0000` (Precision: `0.9844`, Recall: `1.0000`, F1: `0.9921`)
- **Confusion Matrix**: `[[19, 1], [0, 63]]` (19/20 normal correct, 63/63 defective caught)
- **Pixel AUROC**: `0.9816` (Precision: `0.4194`, Recall: `0.9799`, F1: `0.5874`)

## 9. Limitations & Future Improvements

- **Single-Category Memory Bank**: Each category requires its own memory bank; currently only `bottle` is extracted in `datasets/mvtec_anomaly_detection/`.
- **Resolution Trade-off**: `224×224` is fast and fits easily in 8GB VRAM, though tiny hairline defects can benefit from higher resolution (`256×256` or `384×384`) or a larger backbone like `WideResNet50_2`.
- **Threshold Sensitivity**: Pixel-level F1 depends on the calibrated threshold; optimizing a separate pixel threshold or using adaptive morphological post-processing can improve mask precision.
