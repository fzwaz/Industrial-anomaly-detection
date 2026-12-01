"""MVTec AD dataset loading, category discovery, and statistics."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.config import DATASET_ROOT
from src.preprocessing import get_image_transform, get_mask_transform

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass
class SampleRecord:
    """Metadata for a single image sample in MVTec AD."""

    image_path: Path
    mask_path: Optional[Path]
    label: int  # 0 = normal (good), 1 = defective
    defect_type: str


def discover_categories(dataset_root: Path = DATASET_ROOT) -> List[str]:
    """Return sorted list of MVTec AD categories present on disk."""
    if not dataset_root.exists():
        return []
    categories = []
    for entry in sorted(dataset_root.iterdir()):
        if entry.is_dir() and ((entry / "train" / "good").exists() or (entry / "test").exists()):
            categories.append(entry.name)
    return categories


def _list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_category_stats(
    category: str, dataset_root: Path = DATASET_ROOT
) -> Dict[str, object]:
    """Inspect a category directory and summarize image counts and dimensions."""
    cat_dir = dataset_root / category
    if not cat_dir.exists():
        raise FileNotFoundError(f"Category directory not found: {cat_dir}")

    train_good = _list_images(cat_dir / "train" / "good")
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"

    defect_counts: Dict[str, int] = {}
    test_good_count = 0
    test_defect_count = 0

    if test_dir.exists():
        for subdir in sorted(test_dir.iterdir()):
            if not subdir.is_dir():
                continue
            imgs = _list_images(subdir)
            defect_counts[subdir.name] = len(imgs)
            if subdir.name == "good":
                test_good_count += len(imgs)
            else:
                test_defect_count += len(imgs)

    sample_dims: Optional[Tuple[int, int]] = None
    if train_good:
        with Image.open(train_good[0]) as img:
            sample_dims = img.size  # (width, height)

    gt_types = (
        sorted(d.name for d in gt_dir.iterdir() if d.is_dir())
        if gt_dir.exists()
        else []
    )

    return {
        "category": category,
        "train_good_count": len(train_good),
        "test_good_count": test_good_count,
        "test_defect_count": test_defect_count,
        "test_total_count": test_good_count + test_defect_count,
        "defect_types": defect_counts,
        "ground_truth_types": gt_types,
        "original_image_size": sample_dims,
    }


class MVTecDataset(Dataset):
    """Lazy-loading PyTorch Dataset for a single MVTec AD category.

    Images are read from disk one sample at a time to keep RAM usage low.
    """

    def __init__(
        self,
        category: str,
        split: str = "train",
        image_size: int = 224,
        dataset_root: Path = DATASET_ROOT,
    ) -> None:
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        self.category = category
        self.split = split
        self.image_size = image_size
        self.dataset_root = Path(dataset_root)
        self.category_dir = self.dataset_root / category

        if not self.category_dir.exists():
            raise FileNotFoundError(
                f"MVTec category '{category}' not found at {self.category_dir}"
            )

        self.image_transform = get_image_transform(image_size)
        self.mask_transform = get_mask_transform(image_size)
        self.samples: List[SampleRecord] = self._collect_samples()

    def _collect_samples(self) -> List[SampleRecord]:
        samples: List[SampleRecord] = []
        if self.split == "train":
            train_good_dir = self.category_dir / "train" / "good"
            for img_path in _list_images(train_good_dir):
                samples.append(
                    SampleRecord(
                        image_path=img_path,
                        mask_path=None,
                        label=0,
                        defect_type="good",
                    )
                )
            return samples

        # split == "test"
        test_dir = self.category_dir / "test"
        gt_dir = self.category_dir / "ground_truth"
        if not test_dir.exists():
            raise FileNotFoundError(f"Test directory not found: {test_dir}")

        for subdir in sorted(test_dir.iterdir()):
            if not subdir.is_dir():
                continue
            defect_type = subdir.name
            is_good = defect_type == "good"
            for img_path in _list_images(subdir):
                mask_path: Optional[Path] = None
                if not is_good:
                    candidate = gt_dir / defect_type / f"{img_path.stem}_mask.png"
                    if candidate.exists():
                        mask_path = candidate
                samples.append(
                    SampleRecord(
                        image_path=img_path,
                        mask_path=mask_path,
                        label=0 if is_good else 1,
                        defect_type=defect_type,
                    )
                )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        record = self.samples[idx]
        with Image.open(record.image_path) as img:
            rgb_img = img.convert("RGB")
            orig_w, orig_h = rgb_img.size
            image_tensor = self.image_transform(rgb_img)

        if record.mask_path is not None and record.mask_path.exists():
            with Image.open(record.mask_path) as m:
                mask_tensor = self.mask_transform(m.convert("L"))
            mask_binary = (mask_tensor.squeeze(0) > 0).to(torch.uint8)
        else:
            mask_binary = torch.zeros(
                (self.image_size, self.image_size), dtype=torch.uint8
            )

        return {
            "image": image_tensor,
            "label": int(record.label),
            "mask": mask_binary,
            "defect_type": record.defect_type,
            "image_path": str(record.image_path),
            "orig_size": (orig_h, orig_w),
        }
