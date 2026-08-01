"""Late-fusion strategies for modality embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    """Concatenate embeddings, then project with a small MLP (MVP default)."""

    def __init__(
        self,
        dims: list[int] | tuple[int, ...],
        *,
        out_dim: int | None = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        in_dim = int(sum(dims))
        self.out_dim = out_dim or in_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, self.out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, embeddings: list[torch.Tensor]) -> torch.Tensor:
        fused = torch.cat(embeddings, dim=-1)
        return self.proj(fused)


class GatedFusion(nn.Module):
    """Optional gated fusion stub (not used in MVP default path)."""

    def __init__(self, dims: list[int] | tuple[int, ...], *, dropout: float = 0.3) -> None:
        super().__init__()
        self.out_dim = int(sum(dims))
        self.gates = nn.ModuleList([nn.Linear(d, d) for d in dims])
        self.proj = nn.Sequential(
            nn.Linear(self.out_dim, self.out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, embeddings: list[torch.Tensor]) -> torch.Tensor:
        gated = [e * torch.sigmoid(g(e)) for e, g in zip(embeddings, self.gates)]
        return self.proj(torch.cat(gated, dim=-1))


class AttentionFusion(nn.Module):
    """Lightweight attention over modality embeddings, then project."""

    def __init__(self, dims: list[int] | tuple[int, ...], *, dropout: float = 0.3) -> None:
        super().__init__()
        # Project each modality to a shared width = max dim
        self.shared_dim = int(max(dims))
        self.projections = nn.ModuleList(
            [nn.Linear(d, self.shared_dim) for d in dims]
        )
        self.score = nn.Linear(self.shared_dim, 1)
        self.out_dim = self.shared_dim
        self.proj = nn.Sequential(
            nn.Linear(self.shared_dim, self.shared_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, embeddings: list[torch.Tensor]) -> torch.Tensor:
        projected = [p(e) for p, e in zip(self.projections, embeddings)]
        stacked = torch.stack(projected, dim=1)  # [B, M, D]
        weights = torch.softmax(self.score(stacked).squeeze(-1), dim=-1)  # [B, M]
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=1)
        return self.proj(fused)


def build_fusion(
    fusion_type: str,
    dims: list[int] | tuple[int, ...],
    *,
    dropout: float = 0.3,
) -> nn.Module:
    key = fusion_type.lower()
    if key == "concat":
        return ConcatFusion(dims, dropout=dropout)
    if key == "gated":
        return GatedFusion(dims, dropout=dropout)
    if key == "attention":
        return AttentionFusion(dims, dropout=dropout)
    raise ValueError(f"Unknown fusion type: {fusion_type!r}")
