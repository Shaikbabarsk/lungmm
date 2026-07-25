"""Modality pairing helpers (CT-primary MVP policy)."""

from __future__ import annotations

import pandas as pd


REQUIRED_MANIFEST_COLUMNS = (
    "sample_id",
    "patient_id",
    "ct_path",
    "xray_path",
    "label",
    "split",
)


def validate_manifest(df: pd.DataFrame, *, require_ct: bool = True) -> pd.DataFrame:
    """Validate manifest schema and CT-primary constraints."""
    missing = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest missing columns: {missing}")

    out = df.copy()
    for col in ("ct_path", "xray_path"):
        out[col] = out[col].fillna("").astype(str)

    if require_ct and (out["ct_path"].str.len() == 0).any():
        raise ValueError("CT-primary policy requires non-empty ct_path for every sample")

    if out["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id in manifest")

    return out


def modality_availability(row: pd.Series) -> dict[str, bool]:
    """Return which modalities are present for a manifest row."""
    ct = bool(str(row.get("ct_path", "")).strip())
    xray = bool(str(row.get("xray_path", "")).strip())
    # Clinical presence is decided at dataset join time; default True if sample exists.
    return {"ct": ct, "xray": xray, "clinical": True}
