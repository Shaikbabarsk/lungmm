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
        # Stretch goal — fall back to concat with a clear error if forced later.
        raise NotImplementedError("Attention fusion is a stretch goal; use concat for MVP")
    raise ValueError(f"Unknown fusion type: {fusion_type!r}")
