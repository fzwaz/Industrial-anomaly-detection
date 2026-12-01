"""Utility helpers for device selection, seeding, and memory management."""

import gc
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return CUDA device if available and preferred, otherwise CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_info() -> Dict[str, Any]:
    """Return hardware and PyTorch environment details."""
    cuda_available = torch.cuda.is_available()
    info: Dict[str, Any] = {
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_available,
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU",
        "vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if cuda_available
            else 0.0
        ),
    }
    return info


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible coreset sampling and evaluation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_memory() -> None:
    """Run Python garbage collection and release cached CUDA memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_dir(path: Path) -> Path:
    """Create a directory (and parents) if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path
