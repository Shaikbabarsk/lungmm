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
    """Label-conditioned proxies with noise (not real patient PHI).

    Includes symptom scores and structured blood-lab proxies for the clinical MLP.
    """
    # Stronger class separation → more reliable clinical + blood signal for demo training.
    base = {
        "benign": dict(
            age=52,
            smoking=0.35,
            cough=0.4,
            chest_pain=0.25,
            weight_loss=0.2,
            shortness_of_breath=0.3,
            wbc=8.5,
            hemoglobin=13.2,
            platelets=240.0,
            neutrophils_pct=58.0,
            lymphocytes_pct=28.0,
            crp=4.0,
            cea=2.5,
        ),
        "malignant": dict(
            age=68,
            smoking=0.85,
            cough=0.8,
            chest_pain=0.7,
            weight_loss=0.75,
            shortness_of_breath=0.8,
            wbc=14.0,
            hemoglobin=11.0,
            platelets=320.0,
            neutrophils_pct=72.0,
            lymphocytes_pct=18.0,
            crp=22.0,
            cea=12.0,
        ),
        "normal": dict(
            age=40,
            smoking=0.08,
            cough=0.08,
            chest_pain=0.05,
            weight_loss=0.03,
            shortness_of_breath=0.05,
            wbc=6.5,
            hemoglobin=14.0,
            platelets=220.0,
            neutrophils_pct=55.0,
            lymphocytes_pct=32.0,
            crp=1.5,
            cea=1.2,
        ),
    }[label]
    out = {
        "age": float(np.clip(base["age"] + rng.normal(0, 4), 25, 90)),
        "smoking": float(np.clip(base["smoking"] + rng.normal(0, 0.05), 0, 1)),
        "cough": float(np.clip(base["cough"] + rng.normal(0, 0.05), 0, 1)),
        "chest_pain": float(np.clip(base["chest_pain"] + rng.normal(0, 0.05), 0, 1)),
        "weight_loss": float(np.clip(base["weight_loss"] + rng.normal(0, 0.05), 0, 1)),
        "shortness_of_breath": float(
            np.clip(base["shortness_of_breath"] + rng.normal(0, 0.05), 0, 1)
        ),
        "wbc": float(np.clip(base["wbc"] + rng.normal(0, 0.8), 3.0, 25.0)),
        "hemoglobin": float(np.clip(base["hemoglobin"] + rng.normal(0, 0.6), 8.0, 18.0)),
        "platelets": float(np.clip(base["platelets"] + rng.normal(0, 25), 100.0, 500.0)),
        "neutrophils_pct": float(
            np.clip(base["neutrophils_pct"] + rng.normal(0, 3), 30.0, 90.0)
        ),
        "lymphocytes_pct": float(
            np.clip(base["lymphocytes_pct"] + rng.normal(0, 3), 5.0, 55.0)
        ),
        "crp": float(np.clip(base["crp"] + rng.normal(0, 1.5), 0.1, 80.0)),
        "cea": float(np.clip(base["cea"] + rng.normal(0, 0.8), 0.2, 40.0)),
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


def create_demo_xray(
    raw_xray: Path,
    per_class: int,
    seed: int,
    base_image: Path | None = None,
) -> None:
    """Write class-folder X-rays for label-matched pairing with CT.

    Images are **synthetic academic demos** (not real labeled clinical X-rays).
    Optional ``base_image`` only provides texture; every class still gets a
    distinct drawn mark so the X-ray branch has a learnable signal.
    """
    rng = np.random.default_rng(seed + 11)
    base: Image.Image | None = None
    if base_image is not None and base_image.is_file():
        base = Image.open(base_image).convert("RGB").resize((224, 224))
        logger.info("Using sample X-ray as texture base only: %s", base_image)
    else:
        logger.info("Generating fully synthetic demo X-ray textures (no external dataset)")

    for label_idx, label in enumerate(CLASS_NAMES):
        class_dir = ensure_dir(raw_xray / label)
        for i in range(per_class):
            if base is not None:
                arr = np.asarray(base, dtype=np.float32).copy()
                arr = arr * (0.88 + 0.06 * label_idx) + rng.normal(0, 4.0, arr.shape)
                img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
            else:
                # Soft chest-like noise field (synthetic; not a real radiograph)
                arr = rng.integers(40, 160, size=(224, 224), dtype=np.uint8)
                arr = (arr.astype(np.float32) * (0.75 + 0.12 * label_idx)).clip(0, 255).astype(
                    np.uint8
                )
                img = Image.fromarray(arr, mode="L").convert("RGB")
                draw_bg = ImageDraw.Draw(img)
                # Faint bilateral “lung field” ovals for a demo silhouette
                draw_bg.ellipse((30, 40, 100, 180), outline=(110, 110, 110), width=2)
                draw_bg.ellipse((124, 40, 194, 180), outline=(110, 110, 110), width=2)

            draw = ImageDraw.Draw(img)
            # Class-conditioned marks for all demos (benign / malignant / normal)
            if label == "malignant":
                cx, cy = int(rng.integers(70, 150)), int(rng.integers(70, 150))
                r = int(rng.integers(16, 30))
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(35, 35, 35))
            elif label == "benign":
                cx, cy = int(rng.integers(60, 160)), int(rng.integers(60, 160))
                r = int(rng.integers(8, 14))
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(95, 95, 95))
            # normal: no mass mark
            img.save(class_dir / f"{label}_{i:03d}.png")


def _list_class_images(root: Path, label: str) -> list[Path]:
    class_dir = root / label
    if not class_dir.is_dir():
        return []
    return sorted(
        p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()
    )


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


def attach_label_matched_xrays(rows: list[dict], xray_root: Path) -> list[dict]:
    """Fill ``xray_path`` by cycling same-class X-rays (label-matched pairing)."""
    pools = {label: _list_class_images(xray_root, label) for label in CLASS_NAMES}
    missing = [label for label, paths in pools.items() if not paths]
    if missing:
        raise FileNotFoundError(
            f"No X-ray images for classes {missing} under {xray_root}. "
            "Run prepare_data with a sample under data/samples/ or demo X-ray generation."
        )
    counters = {label: 0 for label in CLASS_NAMES}
    for row in rows:
        label = row["label"]
        pool = pools[label]
        path = pool[counters[label] % len(pool)]
        counters[label] += 1
        row["xray_path"] = path.relative_to(project_root()).as_posix()
    n_with = sum(1 for r in rows if r["xray_path"])
    logger.info("Paired X-ray for %d/%d samples from %s", n_with, len(rows), xray_root)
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
    parser.add_argument(
        "--xray-root",
        default="",
        help="Optional root with benign/malignant/normal X-ray folders for pairing",
    )
    parser.add_argument(
        "--xray-sample",
        default="",
        help="Optional texture base image; class marks are always applied. Empty = fully synthetic X-rays",
    )
    parser.add_argument("--per-class", type=int, default=24, help="Demo images per class")
    parser.add_argument(
        "--skip-xray",
        action="store_true",
        help="Leave xray_path empty (CT + clinical only)",
    )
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
            "SYNTHETIC DEMO DATA — CT and X-ray images are generated in-repo "
            "(not Kaggle / public clinical corpora). Clinical and blood-lab features "
            "are label-conditioned proxies. pairing_policy=label_matched. "
            "Metrics are for pipeline demonstration only — not a medical diagnosis."
        )
        xray_root = ensure_dir(resolve_path("data/raw/demo_xray"))
        xray_base = resolve_path(args.xray_sample) if args.xray_sample else None
        create_demo_xray(
            xray_root,
            per_class=args.per_class,
            seed=int(cfg.train.seed),
            base_image=xray_base,
        )
    else:
        raw_root = resolve_path(args.raw_root)
        rows = scan_ct_tree(raw_root)
        notes = (
            "Clinical features are synthetic proxies conditioned on label when no "
            "external clinical CSV is supplied. Disclose in report."
        )
        xray_root = resolve_path(args.xray_root) if args.xray_root else None
        if xray_root is None or not xray_root.is_dir():
            # Prefer existing demo_xray if present
            candidate = resolve_path("data/raw/demo_xray")
            xray_root = candidate if candidate.is_dir() else None

    if not args.skip_xray and xray_root is not None:
        rows = attach_label_matched_xrays(rows, xray_root)
        if "pairing_policy=label_matched" not in notes:
            notes += " pairing_policy=label_matched."
    else:
        notes += " pairing_policy=ct_primary (X-ray omitted)."
        logger.warning("X-ray pairing skipped — xray_path will be empty")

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
    xray_filled = int((manifest["xray_path"].astype(str).str.len() > 0).sum())
    logger.info("Wrote %s (%d rows, %d with X-ray)", manifest_path, len(manifest), xray_filled)
    logger.info("Wrote %s (%d rows)", clinical_path, len(clinical))
    logger.info("Split × label counts:\n%s", counts)


if __name__ == "__main__":
    main()
