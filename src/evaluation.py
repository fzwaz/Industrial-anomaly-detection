"""Evaluation pipeline for image-level and pixel-level anomaly detection."""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from src.config import DATASET_ROOT, RESULTS_DIR
from src.dataset import MVTecDataset
from src.patchcore import PatchCoreDetector
from src.preprocessing import denormalize_image
from src.utils import ensure_dir
from src.visualization import create_binary_mask, save_defect_localization_panel


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def _safe_roc_curve(
    y_true: np.ndarray, y_score: np.ndarray, max_points: int = 500
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    auroc = _safe_roc_auc(y_true, y_score)
    if auroc is None:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_score)
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
        fpr = fpr[idx]
        tpr = tpr[idx]
    return fpr, tpr, auroc


def evaluate_detector(
    detector: PatchCoreDetector,
    category: str,
    dataset_root: Path = DATASET_ROOT,
    results_dir: Path = RESULTS_DIR,
    threshold_override: Optional[float] = None,
    save_visuals: bool = True,
    max_visual_samples: int = 8,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Evaluate a fitted detector strictly on the test split of a category."""
    if not detector.is_fitted:
        raise RuntimeError("Detector must be fitted or loaded before evaluation.")

    test_dataset = MVTecDataset(
        category=category,
        split="test",
        image_size=detector.config.image_size,
        dataset_root=dataset_root,
    )
    if len(test_dataset) == 0:
        raise ValueError(f"No test images found for category '{category}'.")

    loader = DataLoader(
        test_dataset,
        batch_size=detector.config.batch_size,
        shuffle=False,
        num_workers=detector.config.num_workers,
    )

    threshold = float(
        threshold_override if threshold_override is not None else detector.threshold
    )

    image_labels: List[int] = []
    image_scores: List[float] = []
    defect_types: List[str] = []
    pixel_gt_list: List[np.ndarray] = []
    pixel_map_list: List[np.ndarray] = []
    sample_records: List[Dict[str, Any]] = []

    total_batches = max(1, len(loader))
    for batch_idx, batch in enumerate(loader):
        images = batch["image"]
        labels = batch["label"].numpy().tolist()
        masks = batch["mask"].numpy()
        d_types = list(batch["defect_type"])
        paths = list(batch["image_path"])

        scores, maps = detector.predict_batch(images)

        for i in range(len(labels)):
            img_rgb = denormalize_image(images[i])
            gt_mask = masks[i].astype(np.uint8)
            amap = maps[i]
            sc = float(scores[i])
            lbl = int(labels[i])

            image_labels.append(lbl)
            image_scores.append(sc)
            defect_types.append(d_types[i])
            pixel_gt_list.append(gt_mask.ravel())
            pixel_map_list.append(amap.ravel())

            sample_records.append(
                {
                    "image_path": paths[i],
                    "defect_type": d_types[i],
                    "label": lbl,
                    "score": sc,
                    "pred_label": int(sc >= threshold),
                    "image_rgb": img_rgb,
                    "gt_mask": gt_mask,
                    "anomaly_map": amap,
                }
            )

        if progress_callback is not None:
            progress_callback(
                (batch_idx + 1) / total_batches,
                f"Evaluating test batch {batch_idx + 1}/{total_batches}",
            )

    y_img_true = np.asarray(image_labels, dtype=np.int64)
    y_img_score = np.asarray(image_scores, dtype=np.float32)
    y_img_pred = (y_img_score >= threshold).astype(np.int64)

    img_auroc = _safe_roc_auc(y_img_true, y_img_score)
    img_precision = float(precision_score(y_img_true, y_img_pred, zero_division=0))
    img_recall = float(recall_score(y_img_true, y_img_pred, zero_division=0))
    img_f1 = float(f1_score(y_img_true, y_img_pred, zero_division=0))
    cm = confusion_matrix(y_img_true, y_img_pred, labels=[0, 1]).tolist()
    image_roc = _safe_roc_curve(y_img_true, y_img_score)

    y_pix_true = np.concatenate(pixel_gt_list, axis=0)
    y_pix_score = np.concatenate(pixel_map_list, axis=0)
    y_pix_pred = (y_pix_score >= threshold).astype(np.uint8)

    pix_auroc = _safe_roc_auc(y_pix_true, y_pix_score)
    pix_precision = float(precision_score(y_pix_true, y_pix_pred, zero_division=0))
    pix_recall = float(recall_score(y_pix_true, y_pix_pred, zero_division=0))
    pix_f1 = float(f1_score(y_pix_true, y_pix_pred, zero_division=0))
    pixel_roc = _safe_roc_curve(y_pix_true, y_pix_score)

    normal_count = int(np.sum(y_img_true == 0))
    anomalous_count = int(np.sum(y_img_true == 1))

    cat_results_dir = ensure_dir(results_dir / category)
    saved_visuals: List[str] = []
    if save_visuals:
        # Pick up to max_visual_samples diverse samples (defective first, then normal)
        defective_samples = [s for s in sample_records if s["label"] == 1]
        normal_samples = [s for s in sample_records if s["label"] == 0]
        chosen = defective_samples[: max(1, max_visual_samples - 2)] + normal_samples[:2]
        for idx, rec in enumerate(chosen[:max_visual_samples]):
            pred_mask = create_binary_mask(rec["anomaly_map"], threshold)
            out_path = cat_results_dir / f"sample_{idx:02d}_{rec['defect_type']}.png"
            save_defect_localization_panel(
                image_rgb=rec["image_rgb"],
                gt_mask=rec["gt_mask"] * 255,
                anomaly_map=rec["anomaly_map"],
                pred_mask=pred_mask,
                score=rec["score"],
                threshold=threshold,
                defect_type=rec["defect_type"],
                save_path=out_path,
            )
            saved_visuals.append(str(out_path))

    metrics_summary = {
        "category": category,
        "threshold": threshold,
        "test_total_images": len(y_img_true),
        "normal_images": normal_count,
        "anomalous_images": anomalous_count,
        "image_auroc": img_auroc,
        "image_precision": img_precision,
        "image_recall": img_recall,
        "image_f1": img_f1,
        "confusion_matrix": cm,
        "pixel_auroc": pix_auroc,
        "pixel_precision": pix_precision,
        "pixel_recall": pix_recall,
        "pixel_f1": pix_f1,
        "saved_visuals": saved_visuals,
    }

    metrics_path = cat_results_dir / "evaluation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    return {
        **metrics_summary,
        "image_roc": image_roc,
        "pixel_roc": pixel_roc,
        "sample_records": sample_records,
        "metrics_path": str(metrics_path),
    }
