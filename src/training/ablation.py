"""Helpers to drop / mask modalities for ablations."""

from __future__ import annotations

import torch


ABLATION_MASKS = {
    "ct_only": (1.0, 0.0, 0.0),
    "xray_only": (0.0, 1.0, 0.0),
    "clinical_only": (0.0, 0.0, 1.0),
    "ct_xray": (1.0, 1.0, 0.0),
    "ct_clinical": (1.0, 0.0, 1.0),
    "full": (1.0, 1.0, 1.0),
}


def apply_ablation_mask(
    modality_mask: torch.Tensor,
    ablation: str = "full",
) -> torch.Tensor:
    """AND the batch modality_mask with a fixed ablation pattern."""
    if ablation not in ABLATION_MASKS:
        raise ValueError(f"Unknown ablation {ablation!r}. Choose from {list(ABLATION_MASKS)}")
    pattern = torch.tensor(ABLATION_MASKS[ablation], device=modality_mask.device, dtype=modality_mask.dtype)
    return modality_mask * pattern.unsqueeze(0)
