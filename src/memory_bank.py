"""Memory bank storage, greedy k-center coreset sampling, and serialization."""

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch


def coreset_subsample(
    embeddings: torch.Tensor,
    ratio: float = 0.10,
    method: str = "kcenter_greedy",
    max_samples: int = 25000,
    seed: int = 42,
    device: Optional[torch.device] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> torch.Tensor:
    """Subsample patch embeddings to a compact representative memory bank.

    Uses greedy k-center coreset selection with random projection for speed
    and low VRAM usage, or random subsampling if requested.
    """
    n_total, dim = embeddings.shape
    if n_total == 0:
        raise ValueError("Cannot subsample an empty embedding tensor.")

    target_k = min(max(1, int(round(n_total * ratio))), max_samples, n_total)
    if target_k >= n_total:
        return embeddings.cpu().float()

    rng = np.random.default_rng(seed)
    if method == "random":
        indices = rng.choice(n_total, size=target_k, replace=False)
        return embeddings[torch.from_numpy(indices).long()].cpu().float()

    if method != "kcenter_greedy":
        raise ValueError(f"Unknown coreset method: {method!r}")

    work_device = device if device is not None else torch.device("cpu")
    proj_dim = min(128, dim)

    # Johnson-Lindenstrauss random projection for fast distance estimation
    torch.manual_seed(seed)
    proj_matrix = torch.randn(dim, proj_dim, device=work_device) / np.sqrt(proj_dim)
    feats = embeddings.to(work_device, dtype=torch.float32) @ proj_matrix

    selected_indices = np.empty(target_k, dtype=np.int64)
    start_idx = int(rng.integers(0, n_total))
    selected_indices[0] = start_idx

    # Initialize minimum squared distances to the first selected center
    diff = feats - feats[start_idx : start_idx + 1]
    min_dists = torch.sum(diff * diff, dim=1)

    report_every = max(1, target_k // 20)
    for i in range(1, target_k):
        next_idx = int(torch.argmax(min_dists).item())
        selected_indices[i] = next_idx

        diff = feats - feats[next_idx : next_idx + 1]
        dists = torch.sum(diff * diff, dim=1)
        min_dists = torch.minimum(min_dists, dists)

        if progress_callback is not None and (i % report_every == 0 or i == target_k - 1):
            progress_callback(
                (i + 1) / target_k,
                f"Coreset sampling: {i + 1}/{target_k} patches",
            )

    del feats, proj_matrix, min_dists, diff, dists
    if work_device.type == "cuda":
        torch.cuda.empty_cache()

    idx_tensor = torch.from_numpy(selected_indices).long()
    return embeddings[idx_tensor].cpu().float()


class MemoryBank:
    """Stores normal patch embeddings and supports chunked nearest-neighbor search."""

    def __init__(self, embeddings: torch.Tensor) -> None:
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got shape {embeddings.shape}")
        self.embeddings: torch.Tensor = embeddings.cpu().float()

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    def nearest_neighbor_distances(
        self,
        query_patches: torch.Tensor,
        n_neighbors: int = 1,
        device: Optional[torch.device] = None,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        """Compute minimum Euclidean distances from query patches (N, D) to the bank."""
        work_device = device if device is not None else torch.device("cpu")
        bank_dev = self.embeddings.to(work_device, dtype=torch.float32)
        queries = query_patches.to(work_device, dtype=torch.float32)

        n_queries = queries.shape[0]
        min_dists_list = []

        with torch.no_grad():
            for start in range(0, n_queries, chunk_size):
                q_chunk = queries[start : start + chunk_size]
                dists = torch.cdist(q_chunk, bank_dev, p=2)
                if n_neighbors <= 1:
                    chunk_min, _ = torch.min(dists, dim=1)
                else:
                    k = min(n_neighbors, bank_dev.shape[0])
                    topk_vals, _ = torch.topk(dists, k=k, dim=1, largest=False)
                    chunk_min = topk_vals.mean(dim=1)
                min_dists_list.append(chunk_min.cpu())

        return torch.cat(min_dists_list, dim=0)

    def save(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> Path:
        """Persist memory bank tensor and metadata to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embeddings": self.embeddings.cpu().float(),
            "metadata": metadata or {},
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, path: Path) -> Tuple["MemoryBank", Dict[str, Any]]:
        """Load a saved memory bank and its metadata from disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Saved model not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        bank = cls(payload["embeddings"])
        metadata = payload.get("metadata", {})
        return bank, metadata
