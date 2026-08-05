"""Shared class maps and clinical feature schema."""

from __future__ import annotations

CLASS_NAMES: tuple[str, ...] = ("benign", "malignant", "normal")
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: dict[int, str] = {idx: name for name, idx in CLASS_TO_ID.items()}

# Order is part of the training/inference contract.
# Symptoms + structured blood-lab fields share the clinical MLP encoder.
CLINICAL_FEATURE_NAMES: tuple[str, ...] = (
    "age",
    "smoking",
    "cough",
    "chest_pain",
    "weight_loss",
    "shortness_of_breath",
    "wbc",
    "hemoglobin",
    "platelets",
    "neutrophils_pct",
    "lymphocytes_pct",
    "crp",
    "cea",
)

MODALITY_NAMES: tuple[str, ...] = ("ct", "xray", "clinical")
MODALITY_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(MODALITY_NAMES)}

DISCLAIMER = "Not a medical diagnosis."
