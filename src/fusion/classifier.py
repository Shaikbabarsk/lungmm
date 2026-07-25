"""Disease classification head (Benign / Malignant / Normal)."""

from __future__ import annotations

import torch
import torch.nn as nn


class DiseaseClassifier(nn.Module):
    """Maps fused embedding → class logits."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int = 3,
        *,
        hidden_dim: int | None = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        hidden = hidden_dim or max(64, in_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        return self.net(fused)
