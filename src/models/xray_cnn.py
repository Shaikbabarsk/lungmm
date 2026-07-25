"""X-ray image encoder: separate CNN weights from CT (domain shift)."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.backbones import build_backbone


class XRayCNNEncoder(nn.Module):
    """Maps X-ray batch ``[B, 3, H, W]`` → embedding ``[B, embed_dim]``."""

    def __init__(
        self,
        backbone: str = "resnet18",
        *,
        pretrained: bool = True,
        embed_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone, feat_dim = build_backbone(backbone, pretrained=pretrained)
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.embed_dim = embed_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(images)
        if feats.ndim > 2:
            feats = torch.flatten(feats, 1)
        return self.projector(feats)
