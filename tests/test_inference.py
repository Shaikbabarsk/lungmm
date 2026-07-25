"""Tests for inference postprocess and predictor."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.inference.postprocess import postprocess_prediction
from src.utils.constants import DISCLAIMER


def test_postprocess_malignant_banner():
    result = postprocess_prediction([0.1, 0.8, 0.1])
    assert result["label_key"] == "malignant"
    assert result["tone"] == "danger"
    assert "Cancer" in result["banner"]
    assert result["uncertain"] is False
    assert abs(sum(result["probs"].values()) - 1.0) < 1e-6
    assert result["disclaimer"] == DISCLAIMER


def test_postprocess_benign_and_normal():
    benign = postprocess_prediction([0.7, 0.2, 0.1])
    normal = postprocess_prediction([0.1, 0.1, 0.8])
    assert benign["tone"] == "warning"
    assert normal["tone"] == "success"


def test_postprocess_marks_uncertain_when_confidence_low():
    result = postprocess_prediction([0.34, 0.33, 0.33])
    assert result["uncertain"] is True
    assert result["confidence"] < 0.5


def test_predictor_on_demo_image():
    ckpt = Path("artifacts/checkpoints/best.pt")
    demo = Path("data/raw/demo_ct/malignant/malignant_000.png")
    if not ckpt.exists() or not demo.exists():
        pytest.skip("Need best.pt and demo image")

    from src.inference.predictor import Predictor

    predictor = Predictor(device="cpu")
    result = predictor.predict(demo, clinical={"age": 60, "smoking": 0.7})
    assert result["label_key"] in {"benign", "malignant", "normal"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert abs(sum(result["probs"].values()) - 1.0) < 1e-5
