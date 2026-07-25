#!/usr/bin/env python3
"""Smoke test: load one multimodal batch and print shapes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.clinical import ClinicalEncoder
from src.data.datasets import LungMMDataset, collate_lungmm
from src.utils.config import load_config
from src.utils.logging import get_logger
from src.utils.paths import project_root, resolve_path
from src.utils.seed import set_seed

logger = get_logger("smoke_dataloader")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--split", default="train")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.train.seed))

    processed = resolve_path(cfg.paths.data_processed)
    manifest = processed / "manifest.csv"
    clinical = processed / "clinical.csv"
    encoder_path = processed / "clinical_encoder.joblib"

    if not manifest.exists() or not clinical.exists():
        raise SystemExit(
            "Missing processed manifests. Run: python scripts/prepare_data.py --demo"
        )

    encoder = ClinicalEncoder.load(encoder_path) if encoder_path.exists() else None
    ds = LungMMDataset(
        manifest,
        clinical,
        split=args.split,
        image_size=int(cfg.data.image_size),
        train=False,
        clinical_encoder=encoder,
        root=project_root(),
    )
    loader = DataLoader(
        ds,
        batch_size=min(args.batch_size, len(ds)),
        shuffle=False,
        collate_fn=collate_lungmm,
    )
    batch = next(iter(loader))

    logger.info("split=%s n=%d", args.split, len(ds))
    logger.info("ct:            %s", tuple(batch["ct"].shape))
    logger.info("xray:          %s", tuple(batch["xray"].shape))
    logger.info("clinical:      %s", tuple(batch["clinical"].shape))
    logger.info("label:         %s", tuple(batch["label"].shape))
    logger.info("modality_mask: %s", tuple(batch["modality_mask"].shape))
    logger.info("ids:           %s", batch["id"])
    assert batch["ct"].ndim == 4 and batch["ct"].shape[1:] == (3, cfg.data.image_size, cfg.data.image_size)
    assert batch["clinical"].shape[-1] == len(encoder.feature_names) if encoder else True
    assert torch.allclose(batch["modality_mask"][:, 0], torch.ones(batch["modality_mask"].shape[0]))
    logger.info("Smoke test OK")


if __name__ == "__main__":
    main()
