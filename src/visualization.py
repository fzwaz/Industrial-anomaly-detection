"""Visualization helpers for anomaly heatmaps, overlays, masks, and evaluation charts."""

from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


def normalize_anomaly_map(
    anomaly_map: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """Normalize an anomaly map to [0, 1] float32."""
    low = float(np.min(anomaly_map) if vmin is None else vmin)
    high = float(np.max(anomaly_map) if vmax is None else vmax)
    if high - low < 1e-8:
        return np.zeros_like(anomaly_map, dtype=np.float32)
    norm = (anomaly_map.astype(np.float32) - low) / (high - low)
    return np.clip(norm, 0.0, 1.0)


def create_heatmap(
    anomaly_map: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """Convert a 2D anomaly map into an RGB uint8 heatmap using JET colormap."""
    norm = normalize_anomaly_map(anomaly_map, vmin=vmin, vmax=vmax)
    uint8_map = (norm * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(uint8_map, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def create_overlay(
    image_rgb: np.ndarray,
    heatmap_rgb: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend an RGB heatmap onto an RGB image."""
    if image_rgb.shape[:2] != heatmap_rgb.shape[:2]:
        heatmap_rgb = cv2.resize(
            heatmap_rgb,
            (image_rgb.shape[1], image_rgb.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    blended = cv2.addWeighted(
        image_rgb.astype(np.float32),
        1.0 - alpha,
        heatmap_rgb.astype(np.float32),
        alpha,
        0.0,
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def create_binary_mask(anomaly_map: np.ndarray, threshold: float) -> np.ndarray:
    """Threshold an anomaly map into a 0/255 uint8 binary defect mask."""
    return ((anomaly_map >= threshold).astype(np.uint8)) * 255


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    labels: Tuple[str, str] = ("Normal", "Anomalous"),
) -> plt.Figure:
    """Create a dark-themed confusion matrix figure."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(4.5, 3.8), facecolor="#0E1117")
    ax.set_facecolor("#0E1117")

    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, color="#E6EDF3", fontsize=10)
    ax.set_yticklabels(labels, color="#E6EDF3", fontsize=10)
    ax.set_xlabel("Predicted", color="#9BA3B4", fontsize=10, labelpad=8)
    ax.set_ylabel("Actual", color="#9BA3B4", fontsize=10, labelpad=8)
    ax.set_title("Image-Level Confusion Matrix", color="#E6EDF3", fontsize=11, pad=10)

    max_val = cm_arr.max() if cm_arr.size else 1
    for i in range(2):
        for j in range(2):
            val = cm_arr[i, j]
            text_color = "#0E1117" if val > max_val * 0.5 else "#E6EDF3"
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color=text_color,
                fontsize=13,
                fontweight="bold",
            )

    for spine in ax.spines.values():
        spine.set_edgecolor("#2A3140")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_roc_curves(
    image_roc: Optional[Tuple[np.ndarray, np.ndarray, Optional[float]]],
    pixel_roc: Optional[Tuple[np.ndarray, np.ndarray, Optional[float]]],
) -> plt.Figure:
    """Plot image-level and pixel-level ROC curves on a dark background."""
    fig, ax = plt.subplots(figsize=(5.2, 4.0), facecolor="#0E1117")
    ax.set_facecolor("#151A23")

    if image_roc is not None and image_roc[2] is not None:
        fpr, tpr, auroc = image_roc
        ax.plot(fpr, tpr, color="#3B82F6", lw=2.2, label=f"Image ROC (AUROC = {auroc:.4f})")

    if pixel_roc is not None and pixel_roc[2] is not None:
        fpr_p, tpr_p, auroc_p = pixel_roc
        ax.plot(fpr_p, tpr_p, color="#F97316", lw=2.2, label=f"Pixel ROC (AUROC = {auroc_p:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="#4B5563", lw=1.2, label="Random")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate", color="#9BA3B4", fontsize=10)
    ax.set_ylabel("True Positive Rate", color="#9BA3B4", fontsize=10)
    ax.set_title("ROC Curves", color="#E6EDF3", fontsize=11, pad=10)
    ax.tick_params(colors="#9BA3B4")
    ax.grid(color="#252D3D", linestyle=":", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2A3140")
    ax.legend(loc="lower right", facecolor="#0E1117", edgecolor="#2A3140", labelcolor="#E6EDF3")
    fig.tight_layout()
    return fig


def save_defect_localization_panel(
    image_rgb: np.ndarray,
    gt_mask: np.ndarray,
    anomaly_map: np.ndarray,
    pred_mask: np.ndarray,
    score: float,
    threshold: float,
    defect_type: str,
    save_path: Path,
) -> Path:
    """Save a 5-panel visual comparison (Input, GT Mask, Heatmap, Overlay, Pred Mask)."""
    heatmap = create_heatmap(anomaly_map)
    overlay = create_overlay(image_rgb, heatmap, alpha=0.45)

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4), facecolor="#0E1117")
    panels = [
        (image_rgb, f"Input ({defect_type})", None),
        (gt_mask, "Ground Truth Mask", "gray"),
        (heatmap, "Anomaly Heatmap", None),
        (overlay, "Heatmap Overlay", None),
        (pred_mask, f"Pred Mask (Score: {score:.2f})", "gray"),
    ]
    for ax, (img, title, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, color="#E6EDF3", fontsize=9.5)
        ax.axis("off")

    fig.suptitle(
        f"Threshold: {threshold:.2f} | Predicted: {'Anomalous' if score >= threshold else 'Normal'}",
        color="#9BA3B4",
        fontsize=10,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_path
