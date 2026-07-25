#!/usr/bin/env python3
"""Evaluate a checkpoint on the test split and write metrics artifacts."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Keep matplotlib cache inside the repo (avoids home-dir permission issues)
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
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
from src.utils.constants import CLASS_NAMES
from src.utils.logging import get_logger
from src.utils.paths import ensure_dir, project_root, resolve_path
from src.utils.seed import set_seed

logger = get_logger("evaluate")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LungMM-Detect checkpoint")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--ablation", default="full")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.train.seed))

    processed = resolve_path(cfg.paths.data_processed)
    ckpt_path = resolve_path(args.checkpoint or cfg.infer.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}. Train first with scripts/train.py")

    encoder = ClinicalEncoder.load(processed / "clinical_encoder.joblib")
    ds = LungMMDataset(
        processed / "manifest.csv",
        processed / "clinical.csv",
        split=args.split,
        image_size=int(cfg.data.image_size),
        train=False,
        clinical_encoder=encoder,
        root=project_root(),
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_lungmm)

    # Prefer no-pretrained init then load weights (architecture must match).
    model = MultimodalLungModel.from_config(cfg, pretrained=False)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])

    trainer = Trainer(
        model,
        device=args.device,
        ablation=args.ablation,
        checkpoint_dir=resolve_path(cfg.paths.checkpoints),
        patience=99,
        config_dict={},
    )
    metrics = trainer.evaluate(loader)

    out_dir = ensure_dir(resolve_path(cfg.paths.metrics))
    metrics_path = out_dir / f"{args.split}_metrics.json"
    serializable = {k: v for k, v in metrics.items() if k != "classification_report"}
    serializable["classification_report"] = metrics.get("classification_report")
    serializable["checkpoint"] = str(ckpt_path)
    serializable["split"] = args.split
    serializable["ablation"] = args.ablation
    metrics_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    cm = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion ({args.split})")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    cm_path = out_dir / f"{args.split}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=140)
    plt.close(fig)

    logger.info("split=%s n=%d", args.split, len(ds))
    logger.info("accuracy=%.3f macro_f1=%.3f", metrics["accuracy"], metrics["macro_f1"])
    logger.info("Wrote %s", metrics_path)
    logger.info("Wrote %s", cm_path)
    print(metrics["classification_report"])


if __name__ == "__main__":
    main()
