"""Clinical tabular MLP encoder."""

from __future__ import annotations

import torch
import torch.nn as nn


class ClinicalMLPEncoder(nn.Module):
    """Maps clinical vector ``[B, n_features]`` → embedding ``[B, embed_dim]``."""

    def __init__(
        self,
        in_features: int,
        *,
        embed_dim: int = 128,
        hidden_dim: int | None = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        hidden = hidden_dim or max(embed_dim, in_features * 2)
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.embed_dim = embed_dim
        self.in_features = in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
