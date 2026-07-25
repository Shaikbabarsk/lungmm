"""Optional multi-task heads (stubs for later — not used in MVP)."""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiTaskHeads(nn.Module):
    """Placeholder for detection / staging / risk heads after MVP is stable."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.detection = nn.Linear(in_dim, 1)
        self.staging = nn.Linear(in_dim, 4)
        self.risk = nn.Linear(in_dim, 1)

    def forward(self, fused: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "detection_logit": self.detection(fused).squeeze(-1),
            "staging_logits": self.staging(fused),
            "risk_score": torch.sigmoid(self.risk(fused)).squeeze(-1),
        }
