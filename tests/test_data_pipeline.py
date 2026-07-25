"""Tests for data utils, splits, clinical encoding, and DataLoader shapes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.clinical import ClinicalEncoder
from src.data.datasets import LungMMDataset, collate_lungmm
from src.data.splits import assert_no_patient_leakage, assign_patient_splits
from src.utils.config import load_config
from src.utils.constants import CLASS_NAMES, CLINICAL_FEATURE_NAMES
from src.utils.seed import set_seed


def test_load_default_config():
    cfg = load_config()
    assert cfg.project.name == "lungmm-detect"
    assert cfg.data.image_size == 224
    assert len(cfg.data.classes) == 3


def test_set_seed_deterministic():
    set_seed(0)
    a = torch.rand(3)
    set_seed(0)
    b = torch.rand(3)
    assert torch.allclose(a, b)


def test_patient_split_no_leakage():
    rows = []
    for i, label in enumerate(CLASS_NAMES * 10):
        rows.append(
            {
                "sample_id": f"s{i}",
                "patient_id": f"p{i}",
                "ct_path": f"x/{i}.png",
                "xray_path": "",
                "label": label,
            }
        )
    df = assign_patient_splits(pd.DataFrame(rows), seed=1)
    assert_no_patient_leakage(df)
    assert set(df["split"]) <= {"train", "val", "test"}


def test_clinical_encoder_roundtrip(tmp_path: Path):
    df = pd.DataFrame(
        [
            {"sample_id": "a", **{n: float(i) for i, n in enumerate(CLINICAL_FEATURE_NAMES)}},
            {"sample_id": "b", **{n: float(i + 1) for i, n in enumerate(CLINICAL_FEATURE_NAMES)}},
        ]
    )
    enc = ClinicalEncoder().fit(df)
    path = tmp_path / "enc.joblib"
    enc.save(path)
    enc2 = ClinicalEncoder.load(path)
    t1 = enc.transform(df)
    t2 = enc2.transform(df)
    assert t1.shape == (2, len(CLINICAL_FEATURE_NAMES))
    assert (t1 == t2).all()


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_dataloader_shapes_if_prepared(split: str):
    processed = Path("data/processed")
    manifest = processed / "manifest.csv"
    clinical = processed / "clinical.csv"
    encoder = processed / "clinical_encoder.joblib"
    if not manifest.exists():
        pytest.skip("Run scripts/prepare_data.py --demo first")

    cfg = load_config()
    enc = ClinicalEncoder.load(encoder)
    ds = LungMMDataset(
        manifest,
        clinical,
        split=split,
        image_size=int(cfg.data.image_size),
        train=False,
        clinical_encoder=enc,
        root=Path("."),
    )
    if len(ds) == 0:
        pytest.skip(f"No rows for split={split}")

    batch = next(
        iter(
            DataLoader(
                ds,
                batch_size=min(4, len(ds)),
                collate_fn=collate_lungmm,
            )
        )
    )
    b = batch["ct"].shape[0]
    assert batch["ct"].shape == (b, 3, 224, 224)
    assert batch["xray"].shape == (b, 3, 224, 224)
    assert batch["clinical"].shape == (b, len(CLINICAL_FEATURE_NAMES))
    assert batch["label"].shape == (b,)
    assert batch["modality_mask"].shape == (b, 3)
