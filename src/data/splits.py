"""Patient-level train/val/test splits (no leakage)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def assign_patient_splits(
    df: pd.DataFrame,
    *,
    patient_col: str = "patient_id",
    label_col: str = "label",
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """Assign ``split`` by patient_id with stratified patient sampling when possible.

    Stratification uses each patient's majority label so rare classes are
    represented across splits when N allows.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1, got {ratios}")

    out = df.copy()
    rng = np.random.default_rng(seed)

    patient_labels = (
        out.groupby(patient_col)[label_col]
        .agg(lambda s: s.value_counts().idxmax())
        .reset_index()
        .rename(columns={label_col: "_patient_label"})
    )

    split_map: dict[str, str] = {}
    for label, group in patient_labels.groupby("_patient_label"):
        patients = group[patient_col].tolist()
        rng.shuffle(patients)
        n = len(patients)
        n_train = int(round(n * ratios[0]))
        n_val = int(round(n * ratios[1]))
        # Ensure at least one train patient when possible
        if n >= 1 and n_train == 0:
            n_train = 1
        if n >= 2 and n_val == 0 and ratios[1] > 0:
            n_val = 1
        n_test = n - n_train - n_val
        if n_test < 0:
            n_val = max(0, n_val + n_test)
            n_test = n - n_train - n_val

        buckets = (
            [("train", patients[:n_train])]
            + [("val", patients[n_train : n_train + n_val])]
            + [("test", patients[n_train + n_val :])]
        )
        for split_name, ids in buckets:
            for pid in ids:
                split_map[pid] = split_name

    out["split"] = out[patient_col].map(split_map)
    if out["split"].isna().any():
        raise RuntimeError("Failed to assign split for some patients")
    return out


def assert_no_patient_leakage(
    df: pd.DataFrame,
    *,
    patient_col: str = "patient_id",
    split_col: str = "split",
) -> None:
    """Raise if any patient_id appears in more than one split."""
    overlap = (
        df.groupby(patient_col)[split_col]
        .nunique()
        .reset_index(name="n_splits")
    )
    bad = overlap[overlap["n_splits"] > 1]
    if not bad.empty:
        raise ValueError(
            f"Patient leakage detected for {len(bad)} patients, e.g. {bad.iloc[0].to_dict()}"
        )
