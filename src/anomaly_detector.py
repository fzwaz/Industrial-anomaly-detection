"""High-level inference helpers for loading models and inspecting images."""

from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from src.config import MODELS_DIR
from src.patchcore import PatchCoreDetector


def get_model_path(category: str, models_dir: Path = MODELS_DIR) -> Path:
    """Return the default checkpoint path for a category."""
    return models_dir / f"{category}_patchcore.pt"


def list_saved_models(models_dir: Path = MODELS_DIR) -> List[str]:
    """Return sorted list of categories that have a saved memory bank."""
    if not models_dir.exists():
        return []
    categories = []
    for p in sorted(models_dir.glob("*_patchcore.pt")):
        categories.append(p.name.replace("_patchcore.pt", ""))
    return categories


def load_detector_for_category(
    category: str,
    models_dir: Path = MODELS_DIR,
    prefer_gpu: bool = True,
) -> PatchCoreDetector:
    """Load the saved PatchCoreDetector for a given category."""
    model_path = get_model_path(category, models_dir=models_dir)
    return PatchCoreDetector.load(model_path, prefer_gpu=prefer_gpu)


def inspect_image_file(
    image_path: Path,
    detector: PatchCoreDetector,
    threshold_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Load an image file from disk and run anomaly detection."""
    with Image.open(image_path) as img:
        return detector.predict_pil(img, threshold_override=threshold_override)
