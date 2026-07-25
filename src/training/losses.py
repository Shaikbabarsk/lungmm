"""Training losses."""

from __future__ import annotations

import torch
import torch.nn as nn


def build_criterion(
    *,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> nn.Module:
    """Cross-entropy for the 3-class disease head."""
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
