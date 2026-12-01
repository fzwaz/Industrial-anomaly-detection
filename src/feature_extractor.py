"""Pretrained ResNet18 intermediate feature extractor for PatchCore."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.feature_extraction import create_feature_extractor


class ResNet18FeatureExtractor(nn.Module):
    """Extract multi-scale spatial patch embeddings from ResNet18 layer2 and layer3.

    ResNet18 is kept frozen in evaluation mode with ImageNet pretrained weights.
    """

    def __init__(
        self,
        patch_neighborhood: int = 3,
        normalize_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.patch_neighborhood = patch_neighborhood
        self.normalize_embeddings = normalize_embeddings

        try:
            weights = ResNet18_Weights.IMAGENET1K_V1
            backbone = resnet18(weights=weights)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load pretrained ResNet18 (IMAGENET1K_V1) weights. "
                "Ensure internet access is available for the initial weight download "
                "or that the weights are cached in the PyTorch hub directory."
            ) from exc

        self.extractor = create_feature_extractor(
            backbone,
            return_nodes={"layer2": "layer2", "layer3": "layer3"},
        )
        for param in self.extractor.parameters():
            param.requires_grad = False
        self.extractor.eval()

        if patch_neighborhood > 1:
            self.pool = nn.AvgPool2d(
                kernel_size=patch_neighborhood,
                stride=1,
                padding=patch_neighborhood // 2,
            )
        else:
            self.pool = nn.Identity()

    def train(self, mode: bool = True) -> "ResNet18FeatureExtractor":
        """Keep backbone permanently in eval mode even if .train() is called."""
        super().train(False)
        self.extractor.eval()
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Extract combined patch embeddings from an input batch (B, 3, H, W).

        Returns:
            patches: Tensor of shape (B, H2 * W2, 384)
            spatial_shape: Tuple (H2, W2) of the patch grid
        """
        feats = self.extractor(x)
        layer2 = self.pool(feats["layer2"])  # (B, 128, H2, W2)
        layer3 = self.pool(feats["layer3"])  # (B, 256, H3, W3)

        target_size = layer2.shape[-2:]
        layer3_up = F.interpolate(
            layer3,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        combined = torch.cat([layer2, layer3_up], dim=1)  # (B, 384, H2, W2)
        b, c, h, w = combined.shape
        patches = combined.permute(0, 2, 3, 1).reshape(b, h * w, c)

        if self.normalize_embeddings:
            patches = F.normalize(patches, p=2, dim=-1)

        return patches, (h, w)
