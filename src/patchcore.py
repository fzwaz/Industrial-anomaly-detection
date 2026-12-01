"""PatchCore-inspired unsupervised anomaly detection and localization."""

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Subset

from src.config import MODELS_DIR, PatchCoreConfig
from src.dataset import MVTecDataset
from src.feature_extractor import ResNet18FeatureExtractor
from src.memory_bank import MemoryBank, coreset_subsample
from src.preprocessing import preprocess_pil_image
from src.utils import clear_memory, ensure_dir, get_device, set_seed


class PatchCoreDetector:
    """PatchCore-inspired anomaly detector using a frozen ResNet18 backbone."""

    def __init__(self, config: Optional[PatchCoreConfig] = None) -> None:
        self.config = config or PatchCoreConfig()
        self.device = get_device(self.config.prefer_gpu)
        self.feature_extractor = ResNet18FeatureExtractor(
            patch_neighborhood=self.config.patch_neighborhood,
        ).to(self.device)
        self.memory_bank: Optional[MemoryBank] = None
        self.threshold: float = 0.0
        self.calibration_stats: Dict[str, float] = {}
        self.category: Optional[str] = None
        self.train_image_count: int = 0
        self.trained_at: Optional[str] = None

    @property
    def is_fitted(self) -> bool:
        return self.memory_bank is not None and len(self.memory_bank) > 0

    def _extract_dataset_patches(
        self,
        dataset: MVTecDataset | Subset,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        stage_label: str = "Extracting normal patch embeddings",
    ) -> torch.Tensor:
        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
        )
        all_patches: List[torch.Tensor] = []
        total_batches = max(1, len(loader))

        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                images = batch["image"].to(self.device)
                patches, _ = self.feature_extractor(images)
                all_patches.append(patches.reshape(-1, patches.shape[-1]).cpu())
                if progress_callback is not None:
                    progress_callback(
                        (batch_idx + 1) / total_batches,
                        f"{stage_label}: batch {batch_idx + 1}/{total_batches}",
                    )

        return torch.cat(all_patches, dim=0)

    def fit(
        self,
        train_dataset: MVTecDataset,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, Any]:
        """Build the normal memory bank and calibrate the anomaly threshold."""
        if len(train_dataset) == 0:
            raise ValueError("Training dataset is empty.")

        set_seed(self.config.seed)
        self.category = train_dataset.category
        self.train_image_count = len(train_dataset)

        # Step 1: Calibrate threshold using a 15% held-out normal validation split
        n_total = len(train_dataset)
        if n_total >= 20:
            val_count = max(3, int(round(n_total * 0.15)))
            perm = np.random.default_rng(self.config.seed).permutation(n_total)
            val_indices = perm[:val_count].tolist()
            fit_indices = perm[val_count:].tolist()

            if progress_callback:
                progress_callback(0.05, "Extracting validation split for threshold calibration...")
            fit_patches = self._extract_dataset_patches(
                Subset(train_dataset, fit_indices),
                stage_label="Calibration bank extraction",
            )
            cal_bank = MemoryBank(
                coreset_subsample(
                    fit_patches,
                    ratio=self.config.coreset_ratio,
                    method=self.config.coreset_method,
                    max_samples=self.config.max_memory_samples,
                    seed=self.config.seed,
                    device=self.device,
                )
            )
            val_scores = self._score_subset(Subset(train_dataset, val_indices), cal_bank)
            del fit_patches, cal_bank
            clear_memory()
        else:
            val_scores = None

        # Step 2: Extract patches from all normal training images
        def extract_cb(frac: float, msg: str) -> None:
            if progress_callback:
                progress_callback(0.15 + 0.45 * frac, msg)

        all_patches = self._extract_dataset_patches(
            train_dataset,
            progress_callback=extract_cb,
            stage_label="Extracting normal training patches",
        )
        total_patches = int(all_patches.shape[0])

        # Step 3: Coreset sampling
        def coreset_cb(frac: float, msg: str) -> None:
            if progress_callback:
                progress_callback(0.60 + 0.35 * frac, msg)

        coreset_embeddings = coreset_subsample(
            all_patches,
            ratio=self.config.coreset_ratio,
            method=self.config.coreset_method,
            max_samples=self.config.max_memory_samples,
            seed=self.config.seed,
            device=self.device,
            progress_callback=coreset_cb,
        )
        del all_patches
        clear_memory()

        self.memory_bank = MemoryBank(coreset_embeddings)

        # Fallback calibration if dataset was tiny
        if val_scores is None:
            val_scores = self._score_subset(train_dataset, self.memory_bank)

        val_arr = np.asarray(val_scores, dtype=np.float32)
        self.threshold = float(np.percentile(val_arr, self.config.threshold_percentile))
        self.calibration_stats = {
            "normal_val_mean": float(np.mean(val_arr)),
            "normal_val_std": float(np.std(val_arr)),
            "normal_val_max": float(np.max(val_arr)),
            "threshold_percentile": float(self.config.threshold_percentile),
            "calibrated_threshold": self.threshold,
        }
        self.trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        if progress_callback:
            progress_callback(1.0, "Training complete.")

        return {
            "category": self.category,
            "train_images": self.train_image_count,
            "total_patches": total_patches,
            "memory_bank_size": len(self.memory_bank),
            "embedding_dim": self.memory_bank.dim,
            "threshold": self.threshold,
            "calibration_stats": self.calibration_stats,
            "trained_at": self.trained_at,
        }

    def _score_subset(self, dataset: MVTecDataset | Subset, bank: MemoryBank) -> List[float]:
        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
        )
        scores: List[float] = []
        with torch.no_grad():
            for batch in loader:
                images = batch["image"].to(self.device)
                patches, _ = self.feature_extractor(images)
                b, p, d = patches.shape
                dists = bank.nearest_neighbor_distances(
                    patches.reshape(-1, d),
                    n_neighbors=self.config.n_neighbors,
                    device=self.device,
                ).reshape(b, p)
                batch_scores = dists.max(dim=1).values.numpy().tolist()
                scores.extend(batch_scores)
        return scores

    @torch.no_grad()
    def predict_batch(
        self, images: torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run anomaly detection on a preprocessed batch (B, 3, H, W).

        Returns:
            image_scores: np.ndarray of shape (B,)
            anomaly_maps: np.ndarray of shape (B, image_size, image_size)
        """
        if not self.is_fitted or self.memory_bank is None:
            raise RuntimeError("Model is not fitted. Train or load a memory bank first.")

        images = images.to(self.device)
        patches, (h_p, w_p) = self.feature_extractor(images)
        b, p, d = patches.shape

        dists = self.memory_bank.nearest_neighbor_distances(
            patches.reshape(-1, d),
            n_neighbors=self.config.n_neighbors,
            device=self.device,
        )
        patch_scores = dists.reshape(b, h_p, w_p)
        image_scores = patch_scores.reshape(b, p).max(dim=1).values.numpy()

        # Upsample patch-level distance map to input image resolution
        upsampled = F.interpolate(
            patch_scores.unsqueeze(1),
            size=(self.config.image_size, self.config.image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1).numpy()

        # Smooth with Gaussian filter to suppress patch grid artifacts
        if self.config.gaussian_sigma > 0:
            smoothed = np.stack(
                [
                    gaussian_filter(m, sigma=self.config.gaussian_sigma)
                    for m in upsampled
                ],
                axis=0,
            )
        else:
            smoothed = upsampled

        return image_scores.astype(np.float32), smoothed.astype(np.float32)

    def predict_pil(
        self,
        image: Image.Image,
        threshold_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end anomaly detection and localization on a single PIL image."""
        orig_w, orig_h = image.size
        tensor, resized_rgb = preprocess_pil_image(
            image, image_size=self.config.image_size
        )
        scores, maps = self.predict_batch(tensor)
        score = float(scores[0])
        anomaly_map_resized = maps[0]

        # Also upsample anomaly map to original image dimensions
        map_tensor = torch.from_numpy(anomaly_map_resized).unsqueeze(0).unsqueeze(0)
        anomaly_map_orig = (
            F.interpolate(
                map_tensor,
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )
            .squeeze()
            .numpy()
        )

        thresh = float(threshold_override if threshold_override is not None else self.threshold)
        pred_mask = (anomaly_map_resized >= thresh).astype(np.uint8)
        is_anomalous = score >= thresh

        return {
            "anomaly_score": score,
            "threshold": thresh,
            "is_anomalous": bool(is_anomalous),
            "prediction_label": "Anomalous" if is_anomalous else "Normal",
            "anomaly_map": anomaly_map_resized,
            "anomaly_map_original": anomaly_map_orig,
            "pred_mask": pred_mask,
            "resized_rgb": resized_rgb,
            "original_size": (orig_h, orig_w),
        }

    def save(self, path: Optional[Path] = None) -> Path:
        """Save the trained memory bank, config, and calibration metadata."""
        if not self.is_fitted or self.memory_bank is None:
            raise RuntimeError("Cannot save an unfitted detector.")
        if path is None:
            cat = self.category or "unknown"
            path = ensure_dir(MODELS_DIR) / f"{cat}_patchcore.pt"

        metadata = {
            "category": self.category,
            "config": asdict(self.config),
            "threshold": self.threshold,
            "calibration_stats": self.calibration_stats,
            "train_image_count": self.train_image_count,
            "trained_at": self.trained_at,
        }
        return self.memory_bank.save(path, metadata=metadata)

    @classmethod
    def load(
        cls, path: Path, prefer_gpu: bool = True
    ) -> "PatchCoreDetector":
        """Load a trained PatchCoreDetector from a saved checkpoint."""
        bank, metadata = MemoryBank.load(path)
        cfg_dict = dict(metadata.get("config", {}))
        cfg_dict["prefer_gpu"] = prefer_gpu
        if "feature_layers" in cfg_dict and isinstance(cfg_dict["feature_layers"], list):
            cfg_dict["feature_layers"] = tuple(cfg_dict["feature_layers"])
        config = PatchCoreConfig(**cfg_dict)

        detector = cls(config=config)
        detector.memory_bank = bank
        detector.category = metadata.get("category")
        detector.threshold = float(metadata.get("threshold", 0.0))
        detector.calibration_stats = metadata.get("calibration_stats", {})
        detector.train_image_count = int(metadata.get("train_image_count", 0))
        detector.trained_at = metadata.get("trained_at")
        return detector
