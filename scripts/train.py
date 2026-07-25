#!/usr/bin/env python3
"""Train MultimodalLungModel and save best.pt by val macro-F1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.clinical import ClinicalEncoder
from src.data.datasets import LungMMDataset, collate_lungmm
from src.fusion import MultimodalLungModel
from src.training import Trainer
from src.utils.config import load_config
from src.utils.logging import get_logger
from src.utils.paths import ensure_dir, project_root, resolve_path
from src.utils.seed import set_seed

logger = get_logger("train")


def _cfg_to_dict(cfg) -> dict:
    return json.loads(json.dumps(cfg))


def make_loader(
    split: str,
    *,
    cfg,
    encoder: ClinicalEncoder,
    shuffle: bool,
    batch_size: int,
) -> DataLoader:
    processed = resolve_path(cfg.paths.data_processed)
    ds = LungMMDataset(
        processed / "manifest.csv",
        processed / "clinical.csv",
        split=split,
        image_size=int(cfg.data.image_size),
        train=(split == "train"),
        clinical_encoder=encoder,
        root=project_root(),
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_lungmm,
        num_workers=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LungMM-Detect multimodal model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--ablation", default="full", help="full|ct_only|ct_clinical|...")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.train.seed))

    processed = resolve_path(cfg.paths.data_processed)
    manifest = processed / "manifest.csv"
    encoder_path = processed / "clinical_encoder.joblib"
    if not manifest.exists():
        raise SystemExit("Missing data/processed/manifest.csv — run: python scripts/prepare_data.py --demo")

    encoder = ClinicalEncoder.load(encoder_path)
    batch_size = int(args.batch_size or cfg.train.batch_size)
    # Safer default on CPU for laptops
    if (args.device or cfg.train.device) in {"auto", "cpu"} and not torch.cuda.is_available():
        batch_size = min(batch_size, 8)

    train_loader = make_loader("train", cfg=cfg, encoder=encoder, shuffle=True, batch_size=batch_size)
    val_loader = make_loader("val", cfg=cfg, encoder=encoder, shuffle=False, batch_size=batch_size)

    model = MultimodalLungModel.from_config(cfg, pretrained=not args.no_pretrained)
    ckpt_dir = ensure_dir(resolve_path(cfg.paths.checkpoints))
    logs_dir = ensure_dir(resolve_path(cfg.paths.logs))

    trainer = Trainer(
        model,
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
        device=str(args.device or cfg.train.device),
        ablation=args.ablation,
        checkpoint_dir=ckpt_dir,
        patience=int(cfg.train.early_stopping_patience),
        config_dict=_cfg_to_dict(cfg),
    )

    epochs = int(args.epochs or cfg.train.epochs)
    logger.info(
        "Starting train | epochs=%d batch=%d ablation=%s device=%s n_train=%d n_val=%d",
        epochs,
        batch_size,
        args.ablation,
        trainer.device,
        len(train_loader.dataset),
        len(val_loader.dataset),
    )
    result = trainer.fit(train_loader, val_loader, epochs=epochs)

    history_path = logs_dir / "train_history.json"
    history_path.write_text(json.dumps(result["history"], indent=2), encoding="utf-8")
    best_metrics_path = logs_dir / "best_val_metrics.json"
    # confusion matrix etc. may contain numpy types already converted
    serializable = {k: v for k, v in (result["best_metrics"] or {}).items() if k != "classification_report"}
    serializable["classification_report"] = (result["best_metrics"] or {}).get("classification_report")
    best_metrics_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    logger.info("Done. best checkpoint: %s", result["best_path"])
    logger.info("History → %s", history_path)


if __name__ == "__main__":
    main()
