#!/usr/bin/env python3
"""Smoke test: random tensors through MultimodalLungModel; print shapes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fusion import MultimodalLungModel
from src.utils.config import load_config
from src.utils.constants import CLINICAL_FEATURE_NAMES
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger("smoke_model")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Load ImageNet backbone weights (needs network on first run)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.train.seed))

    # Default: random init (offline-friendly). Use --pretrained for ImageNet weights.
    model = MultimodalLungModel.from_config(cfg, pretrained=bool(args.pretrained))
    model.eval()

    b = args.batch_size
    size = int(cfg.data.image_size)
    n_cli = len(list(cfg.data.clinical_features)) if hasattr(cfg.data, "clinical_features") else len(CLINICAL_FEATURE_NAMES)

    ct = torch.randn(b, 3, size, size)
    xray = torch.randn(b, 3, size, size)
    clinical = torch.randn(b, n_cli)
    # CT present, X-ray missing, clinical present — CT-primary demo path
    mask = torch.tensor([[1.0, 0.0, 1.0]] * b)

    with torch.no_grad():
        out = model(ct, xray, clinical, modality_mask=mask)

    probs = out["probs"]
    logger.info("logits:  %s", tuple(out["logits"].shape))
    logger.info("probs:   %s", tuple(probs.shape))
    logger.info("fused:   %s", tuple(out["fused"].shape))
    logger.info("prob row0 sums to %.4f → %s", float(probs[0].sum()), probs[0].tolist())
    assert probs.shape == (b, int(cfg.model.num_classes))
    assert torch.allclose(probs.sum(dim=-1), torch.ones(b), atol=1e-5)
    logger.info("Smoke model OK (CT-only mask path)")


if __name__ == "__main__":
    main()
