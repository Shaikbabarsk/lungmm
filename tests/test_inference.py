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
    assert result["detection"] == "Cancer"
    assert result["staging"] == "Stage III"  # 0.80 malignant → < 0.90
    assert result["risk_pct"] == 80.0


def test_postprocess_benign_and_normal():
    benign = postprocess_prediction([0.7, 0.2, 0.1])
    normal = postprocess_prediction([0.1, 0.1, 0.8])
    assert benign["tone"] == "warning"
    assert normal["tone"] == "success"
    assert benign["detection"] == "No Cancer"
    assert benign["staging"] == "N/A"
    assert benign["risk_pct"] == 20.0
    assert normal["detection"] == "No Cancer"
    assert normal["staging"] == "N/A"


def test_postprocess_marks_uncertain_when_confidence_low():
    result = postprocess_prediction([0.34, 0.33, 0.33])
    assert result["uncertain"] is True
    assert result["confidence"] < 0.5


def test_postprocess_staging_bands():
    stage_i = postprocess_prediction([0.2, 0.55, 0.25])
    assert stage_i["detection"] == "Cancer"
    assert stage_i["staging"] == "Stage I"
    stage_iv = postprocess_prediction([0.02, 0.95, 0.03])
    assert stage_iv["staging"] == "Stage IV"


def test_outcomes_from_visit_matches_postprocess():
    from src.inference.postprocess import outcomes_from_visit

    probs = {"benign": 0.1, "malignant": 0.8, "normal": 0.1}
    rebuilt = outcomes_from_visit(label="malignant", probs=probs, confidence=0.8)
    assert rebuilt["detection"] == "Cancer"
    assert rebuilt["staging"] == "Stage III"
    assert rebuilt["risk_pct"] == 80.0


def test_predictor_on_demo_image():
    ckpt = Path("artifacts/checkpoints/best.pt")
    demo = Path("data/raw/demo_ct/malignant/malignant_000.png")
    xray = Path("data/samples/chest_xray.jpg")
    if not ckpt.exists() or not demo.exists():
        pytest.skip("Need best.pt and demo image")
    if not xray.exists():
        xray = Path("data/raw/demo_xray/malignant/malignant_000.png")
    if not xray.exists():
        pytest.skip("Need a sample X-ray image")

    from src.inference.predictor import Predictor

    predictor = Predictor(device="cpu")
    clinical = {
        "age": 60,
        "smoking": 0.7,
        "cough": 0.5,
        "chest_pain": 0.4,
        "weight_loss": 0.4,
        "shortness_of_breath": 0.4,
        "wbc": 12.0,
        "hemoglobin": 11.5,
        "platelets": 280.0,
        "neutrophils_pct": 70.0,
        "lymphocytes_pct": 20.0,
        "crp": 15.0,
        "cea": 8.0,
    }
    result = predictor.predict(demo, xray_source=xray, clinical=clinical)
    assert result["label_key"] in {"benign", "malignant", "normal"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert abs(sum(result["probs"].values()) - 1.0) < 1e-5
    assert result["modalities_used"]["ct"] and result["modalities_used"]["xray"]
