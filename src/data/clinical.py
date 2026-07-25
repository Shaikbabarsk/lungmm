"""Clinical tabular encoding, imputation, and scaling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.utils.constants import CLINICAL_FEATURE_NAMES


class ClinicalEncoder:
    """Fit on train clinical rows; transform any split / inference row."""

    def __init__(self, feature_names: tuple[str, ...] = CLINICAL_FEATURE_NAMES):
        self.feature_names = list(feature_names)
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self._fitted = False

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_names if c not in df.columns]
        if missing:
            raise KeyError(f"Clinical columns missing: {missing}")
        return df[self.feature_names].to_numpy(dtype=np.float64)

    def fit(self, df: pd.DataFrame) -> ClinicalEncoder:
        x = self._matrix(df)
        x = self.imputer.fit_transform(x)
        self.scaler.fit(x)
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("ClinicalEncoder must be fit before transform")
        x = self.imputer.transform(self._matrix(df))
        return self.scaler.transform(x).astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def transform_row(self, values: dict[str, Any]) -> np.ndarray:
        row = {name: values.get(name, np.nan) for name in self.feature_names}
        return self.transform(pd.DataFrame([row]))[0]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": self.feature_names,
            "imputer": self.imputer,
            "scaler": self.scaler,
            "fitted": self._fitted,
        }
        joblib.dump(payload, path)
        meta = {"feature_names": self.feature_names, "n_features": self.n_features}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ClinicalEncoder:
        payload = joblib.load(path)
        enc = cls(feature_names=tuple(payload["feature_names"]))
        enc.imputer = payload["imputer"]
        enc.scaler = payload["scaler"]
        enc._fitted = bool(payload.get("fitted", True))
        return enc
