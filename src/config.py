"""Central configuration for the Industrial Defect Detection system."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_ROOT: Path = PROJECT_ROOT / "datasets" / "mvtec_anomaly_detection"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

MVTEC_CATEGORIES: Tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)

DEFAULT_CATEGORY: str = "bottle"

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class PatchCoreConfig:
    """Hyperparameters for the PatchCore-inspired anomaly detector.

    Defaults are tuned for an 8GB VRAM laptop GPU (e.g., RTX 5060 Laptop)
    and 16GB system RAM.
    """

    backbone: str = "resnet18"
    feature_layers: Tuple[str, ...] = ("layer2", "layer3")
    image_size: int = 224
    batch_size: int = 16
    num_workers: int = 0  # Safe default on Windows
    patch_neighborhood: int = 3
    coreset_ratio: float = 0.10
    coreset_method: str = "kcenter_greedy"
    max_memory_samples: int = 25000
    n_neighbors: int = 1
    gaussian_sigma: float = 4.0
    threshold_percentile: float = 99.0
    seed: int = 42
    prefer_gpu: bool = True
    extra_metadata: dict = field(default_factory=dict)
