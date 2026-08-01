#!/usr/bin/env python3
"""Run modality ablations A–F and write a summary table for the report."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.clinical import ClinicalEncoder
from src.data.datasets import LungMMDataset, collate_lungmm
from src.fusion import MultimodalLungModel
from src.training import Trainer
from src.training.ablation import ABLATION_MASKS
from src.utils.config import load_config
from src.utils.logging import get_logger
from src.utils.paths import ensure_dir, project_root, resolve_path
from src.utils.seed import set_seed

logger = get_logger("run_ablations")


def _cfg_to_dict(cfg) -> dict:
    return json.loads(json.dumps(cfg))


def make_loader(split: str, *, cfg, encoder: ClinicalEncoder, shuffle: bool, batch_size: int) -> DataLoader:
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
    parser = argparse.ArgumentParser(description="Train/eval ablation matrix")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument(
        "--ablations",
        nargs="*",
        default=list(ABLATION_MASKS.keys()),
        help="Subset of ablation keys",
    )
    args = parser.parse_args()

    cfg = load_config()
    set_seed(int(cfg.train.seed))
    processed = resolve_path(cfg.paths.data_processed)
    if not (processed / "manifest.csv").exists():
        raise SystemExit("Run: python scripts/prepare_data.py --demo")

    encoder = ClinicalEncoder.load(processed / "clinical_encoder.joblib")
    batch = args.batch_size
    train_loader = make_loader("train", cfg=cfg, encoder=encoder, shuffle=True, batch_size=batch)
    val_loader = make_loader("val", cfg=cfg, encoder=encoder, shuffle=False, batch_size=batch)
    test_loader = make_loader("test", cfg=cfg, encoder=encoder, shuffle=False, batch_size=batch)

    out_dir = ensure_dir(resolve_path(cfg.paths.metrics))
    rows = []
    for name in args.ablations:
        if name not in ABLATION_MASKS:
            logger.warning("Skip unknown ablation %s", name)
            continue
        logger.info("=== Ablation: %s ===", name)
        model = MultimodalLungModel.from_config(cfg, pretrained=bool(args.pretrained))
        ckpt_dir = ensure_dir(resolve_path(cfg.paths.checkpoints) / f"ablation_{name}")
        trainer = Trainer(
            model,
            lr=float(cfg.train.lr),
            weight_decay=float(cfg.train.weight_decay),
            device=str(cfg.train.device),
            ablation=name,
            checkpoint_dir=ckpt_dir,
            patience=int(cfg.train.early_stopping_patience),
            config_dict=_cfg_to_dict(cfg),
        )
        trainer.fit(train_loader, val_loader, epochs=args.epochs)
        test_metrics = trainer.evaluate(test_loader)
        row = {
            "ablation": name,
            "mask": str(ABLATION_MASKS[name]),
            "test_accuracy": test_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_roc_auc": test_metrics.get("roc_auc_ovr_macro"),
            "malignant_fpr": test_metrics.get("malignant_false_positive_rate"),
        }
        rows.append(row)
        (ckpt_dir / "test_metrics.json").write_text(
            json.dumps(
                {k: v for k, v in test_metrics.items() if k != "classification_report"},
                indent=2,
            ),
            encoding="utf-8",
        )

    if not rows:
        raise SystemExit("No ablations ran")

    csv_path = out_dir / "ablation_summary.csv"
    md_path = out_dir / "ablation_summary.md"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Ablation summary",
        "",
        "| Ablation | Accuracy | Macro-F1 | ROC-AUC | Malignant FPR |",
        "|----------|----------|----------|---------|---------------|",
    ]
    for r in rows:
        auc = r["test_roc_auc"]
        fpr = r["malignant_fpr"]
        lines.append(
            f"| {r['ablation']} | {r['test_accuracy']:.3f} | {r['test_macro_f1']:.3f} | "
            f"{'n/a' if auc is None else f'{auc:.3f}'} | "
            f"{'n/a' if fpr is None else f'{fpr:.3f}'} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote %s", csv_path)
    logger.info("Wrote %s", md_path)


if __name__ == "__main__":
    main()
