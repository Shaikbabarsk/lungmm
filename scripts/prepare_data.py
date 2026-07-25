#!/usr/bin/env python3
"""Build processed manifests from raw CT folders or a synthetic demo set.

Usage:
  python scripts/prepare_data.py --demo
  python scripts/prepare_data.py --raw-root data/raw/ct

Expected real-data layout (IQ-OTH/NCCD-style):
  data/raw/ct/benign/*.jpg|png
  data/raw/ct/malignant/*.jpg|png
  data/raw/ct/normal/*.jpg|png

Clinical features for --demo (and for missing clinical on real imports) are
documented synthetic proxies — disclose in the academic report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.clinical import ClinicalEncoder
from src.data.splits import assert_no_patient_leakage, assign_patient_splits
from src.utils.config import load_config
from src.utils.constants import CLASS_NAMES, CLINICAL_FEATURE_NAMES
from src.utils.logging import get_logger
from src.utils.paths import ensure_dir, project_root, resolve_path
from src.utils.seed import set_seed

logger = get_logger("prepare_data")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _synthetic_clinical(label: str, rng: np.random.Generator) -> dict[str, float]:
    """Label-conditioned proxies with noise (not real patient PHI)."""
    base = {
        "benign": dict(age=52, smoking=0.35, cough=0.4, chest_pain=0.2, weight_loss=0.15, shortness_of_breath=0.25),
        "malignant": dict(age=64, smoking=0.75, cough=0.7, chest_pain=0.55, weight_loss=0.6, shortness_of_breath=0.65),
        "normal": dict(age=45, smoking=0.15, cough=0.15, chest_pain=0.08, weight_loss=0.05, shortness_of_breath=0.1),
    }[label]
    out = {
        "age": float(np.clip(base["age"] + rng.normal(0, 6), 25, 90)),
        "smoking": float(np.clip(base["smoking"] + rng.normal(0, 0.08), 0, 1)),
        "cough": float(np.clip(base["cough"] + rng.normal(0, 0.08), 0, 1)),
        "chest_pain": float(np.clip(base["chest_pain"] + rng.normal(0, 0.08), 0, 1)),
        "weight_loss": float(np.clip(base["weight_loss"] + rng.normal(0, 0.08), 0, 1)),
        "shortness_of_breath": float(np.clip(base["shortness_of_breath"] + rng.normal(0, 0.08), 0, 1)),
    }
    return out


def create_demo_raw(raw_demo: Path, per_class: int, seed: int) -> None:
    """Write small synthetic CT PNGs under class folders for pipeline smoke tests."""
    rng = np.random.default_rng(seed)
    for label_idx, label in enumerate(CLASS_NAMES):
        class_dir = ensure_dir(raw_demo / label)
        for i in range(per_class):
            # Distinct-ish textures per class for sanity checks (not clinically meaningful).
            arr = rng.integers(20, 200, size=(128, 128), dtype=np.uint8)
            arr = (arr.astype(np.float32) * (0.6 + 0.2 * label_idx)).clip(0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="L").convert("RGB")
            draw = ImageDraw.Draw(img)
            # Simple nodule-like blob for malignant/benign
            if label != "normal":
                cx, cy = int(rng.integers(40, 90)), int(rng.integers(40, 90))
                r = int(rng.integers(8, 18 if label == "malignant" else 12))
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(220, 220, 220))
            img.save(class_dir / f"{label}_{i:03d}.png")


def scan_ct_tree(raw_root: Path) -> list[dict]:
    rows: list[dict] = []
    for label in CLASS_NAMES:
        class_dir = raw_root / label
        if not class_dir.is_dir():
            logger.warning("Missing class folder: %s", class_dir)
            continue
        for path in sorted(class_dir.rglob("*")):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            sample_id = f"{label}_{path.stem}"
            # One patient per image for public CT sets unless ID is encoded in name.
            patient_id = sample_id
            rel = path.relative_to(project_root()).as_posix()
            rows.append(
                {
                    "sample_id": sample_id,
                    "patient_id": patient_id,
                    "ct_path": rel,
                    "xray_path": "",
                    "label": label,
                }
            )
    if not rows:
        raise FileNotFoundError(
            f"No images found under {raw_root}/{{{','.join(CLASS_NAMES)}}}/"
        )
    return rows


def build_tables(
    rows: list[dict],
    *,
    seed: int,
    ratios: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    manifest = pd.DataFrame(rows)
    clinical_rows = []
    for _, row in manifest.iterrows():
        feats = _synthetic_clinical(row["label"], rng)
        feats["sample_id"] = row["sample_id"]
        clinical_rows.append(feats)
    clinical = pd.DataFrame(clinical_rows)[["sample_id", *CLINICAL_FEATURE_NAMES]]

    manifest = assign_patient_splits(
        manifest,
        ratios=ratios,
        seed=seed,
    )
    assert_no_patient_leakage(manifest)
    return manifest, clinical


def fit_and_save_encoder(
    clinical: pd.DataFrame,
    manifest: pd.DataFrame,
    out_path: Path,
) -> None:
    train_ids = set(manifest.loc[manifest["split"] == "train", "sample_id"])
    train_cli = clinical[clinical["sample_id"].isin(train_ids)]
    enc = ClinicalEncoder()
    enc.fit(train_cli)
    enc.save(out_path)
    logger.info("Saved clinical encoder → %s (fit on %d train rows)", out_path, len(train_cli))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare LungMM-Detect manifests")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Create synthetic CT demo images and manifests (for smoke tests)",
    )
    parser.add_argument(
        "--raw-root",
        default="data/raw/ct",
        help="Root with benign/malignant/normal image folders",
    )
    parser.add_argument("--per-class", type=int, default=24, help="Demo images per class")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.train.seed))
    processed = ensure_dir(resolve_path(cfg.paths.data_processed))

    if args.demo:
        raw_demo = ensure_dir(resolve_path("data/raw/demo_ct"))
        logger.info("Creating synthetic demo CT set under %s", raw_demo)
        create_demo_raw(raw_demo, per_class=args.per_class, seed=int(cfg.train.seed))
        rows = scan_ct_tree(raw_demo)
        notes = (
            "SYNTHETIC DEMO DATA — clinical features are engineered proxies; "
            "images are not real scans. pairing_policy=ct_primary."
        )
    else:
        raw_root = resolve_path(args.raw_root)
        rows = scan_ct_tree(raw_root)
        notes = (
            "Clinical features are synthetic proxies conditioned on label when no "
            "external clinical CSV is supplied. Disclose in report. pairing_policy=ct_primary."
        )

    manifest, clinical = build_tables(
        rows,
        seed=int(cfg.train.seed),
        ratios=list(cfg.data.split_ratios),
    )

    manifest_path = processed / "manifest.csv"
    clinical_path = processed / "clinical.csv"
    notes_path = processed / "DATA_NOTES.txt"
    encoder_path = processed / "clinical_encoder.joblib"

    manifest.to_csv(manifest_path, index=False)
    clinical.to_csv(clinical_path, index=False)
    notes_path.write_text(notes + "\n", encoding="utf-8")
    fit_and_save_encoder(clinical, manifest, encoder_path)

    counts = manifest.groupby(["split", "label"]).size().unstack(fill_value=0)
    logger.info("Wrote %s (%d rows)", manifest_path, len(manifest))
    logger.info("Wrote %s (%d rows)", clinical_path, len(clinical))
    logger.info("Split × label counts:\n%s", counts)


if __name__ == "__main__":
    main()
