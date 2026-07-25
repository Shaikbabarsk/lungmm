"""Shared vision backbone factories."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


SUPPORTED_BACKBONES = ("resnet18", "efficientnet_b0")


def build_backbone(name: str = "resnet18", *, pretrained: bool = True) -> tuple[nn.Module, int]:
    """Return (feature_extractor, feature_dim) with the classification head removed.

    The extractor outputs a flat vector per image (after global pool).
    """
    key = name.lower().replace("-", "_")
    weights = None

    if key == "resnet18":
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
        net = models.resnet18(weights=weights)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        return net, feat_dim

    if key == "efficientnet_b0":
        if pretrained:
            weights = models.EfficientNet_B0_Weights.DEFAULT
        net = models.efficientnet_b0(weights=weights)
        feat_dim = net.classifier[1].in_features
        net.classifier = nn.Identity()
        return net, feat_dim

    raise ValueError(
        f"Unsupported backbone {name!r}. Choose one of: {', '.join(SUPPORTED_BACKBONES)}"
    )
