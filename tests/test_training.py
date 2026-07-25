"""Tests for training metrics and a tiny train smoke run."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.datasets import collate_lungmm
from src.fusion import MultimodalLungModel
from src.training import EarlyStopping, Trainer, compute_classification_metrics
from src.utils.constants import CLINICAL_FEATURE_NAMES
from src.utils.seed import set_seed


def test_metrics_basic():
    y_true = [0, 1, 2, 1]
    y_pred = [0, 1, 1, 1]
    y_prob = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.2, 0.6, 0.2],
            [0.1, 0.7, 0.2],
        ]
    )
    m = compute_classification_metrics(y_true, y_pred, y_prob)
    assert "accuracy" in m and "macro_f1" in m
    assert m["confusion_matrix"] is not None


def test_early_stopping_triggers():
    es = EarlyStopping(patience=2, mode="max")
    assert es.step(0.5) is True
    assert es.step(0.4) is False
    assert es.should_stop is False
    assert es.step(0.41) is False
    assert es.should_stop is True


def test_trainer_one_epoch_smoke(tmp_path):
    set_seed(0)

    class TinyDS(torch.utils.data.Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, idx):
            return {
                "ct": torch.randn(3, 64, 64),
                "xray": torch.zeros(3, 64, 64),
                "clinical": torch.randn(len(CLINICAL_FEATURE_NAMES)),
                "label": torch.tensor(idx % 3, dtype=torch.long),
                "id": f"s{idx}",
                "modality_mask": torch.tensor([1.0, 0.0, 1.0]),
            }

    # Tiny images: rebuild model with default 224 is heavy; use 224 random still OK for 1 epoch small.
    class TinyDS224(torch.utils.data.Dataset):
        def __len__(self):
            return 6

        def __getitem__(self, idx):
            return {
                "ct": torch.randn(3, 224, 224),
                "xray": torch.zeros(3, 224, 224),
                "clinical": torch.randn(len(CLINICAL_FEATURE_NAMES)),
                "label": torch.tensor(idx % 3, dtype=torch.long),
                "id": f"s{idx}",
                "modality_mask": torch.tensor([1.0, 0.0, 1.0]),
            }

    loader = DataLoader(TinyDS224(), batch_size=2, collate_fn=collate_lungmm)
    model = MultimodalLungModel(
        pretrained=False,
        img_embed_dim=32,
        clinical_embed_dim=16,
        clinical_in_features=len(CLINICAL_FEATURE_NAMES),
        dropout=0.0,
    )
    trainer = Trainer(
        model,
        lr=1e-3,
        device="cpu",
        ablation="ct_clinical",
        checkpoint_dir=tmp_path,
        patience=2,
    )
    result = trainer.fit(loader, loader, epochs=1)
    assert (tmp_path / "best.pt").exists()
    assert result["best_metrics"]
    assert "macro_f1" in result["best_metrics"]
