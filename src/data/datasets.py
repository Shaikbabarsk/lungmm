"""Multimodal PyTorch dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.clinical import ClinicalEncoder
from src.data.pairing import validate_manifest
from src.data.transforms import build_image_transforms, empty_image_tensor, load_rgb_image
from src.utils.constants import CLASS_TO_ID, CLINICAL_FEATURE_NAMES
from src.utils.paths import resolve_path


class LungMMDataset(Dataset):
    """Returns CT, optional X-ray, clinical vector, label, id, modality_mask."""

    def __init__(
        self,
        manifest_path: str | Path,
        clinical_path: str | Path,
        *,
        split: str | None = None,
        image_size: int = 224,
        train: bool = False,
        clinical_encoder: ClinicalEncoder | None = None,
        root: str | Path | None = None,
    ) -> None:
        self.root = resolve_path(root) if root else resolve_path(".")
        self.image_size = image_size
        self.transform = build_image_transforms(image_size=image_size, train=train)

        manifest = pd.read_csv(manifest_path)
        manifest = validate_manifest(manifest, require_ct=True)
        if split is not None:
            manifest = manifest[manifest["split"] == split].reset_index(drop=True)
        if manifest.empty:
            raise ValueError(f"No rows for split={split!r} in {manifest_path}")

        clinical = pd.read_csv(clinical_path)
        if "sample_id" not in clinical.columns:
            raise ValueError("clinical.csv must include sample_id")

        self.df = manifest.merge(clinical, on="sample_id", how="left", suffixes=("", "_cli"))
        self.encoder = clinical_encoder or ClinicalEncoder(feature_names=CLINICAL_FEATURE_NAMES)

        # If encoder not fitted, fit on this frame (caller should prefer train-only fit).
        if not self.encoder._fitted:
            self.encoder.fit(self.df)

        self.clinical_matrix = self.encoder.transform(self.df)

    def __len__(self) -> int:
        return len(self.df)

    def _resolve(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        ct_path = str(row["ct_path"]).strip()
        xray_path = str(row.get("xray_path", "") or "").strip()

        ct = self.transform(load_rgb_image(str(self._resolve(ct_path))))
        if xray_path:
            xray = self.transform(load_rgb_image(str(self._resolve(xray_path))))
            xray_present = 1.0
        else:
            xray = empty_image_tensor(self.image_size)
            xray_present = 0.0

        clinical = torch.from_numpy(self.clinical_matrix[idx])
        label_name = str(row["label"]).strip().lower()
        if label_name not in CLASS_TO_ID:
            raise KeyError(f"Unknown label {label_name!r} for sample {row['sample_id']}")
        label = CLASS_TO_ID[label_name]

        # modality_mask: [ct, xray, clinical]
        mask = torch.tensor([1.0, xray_present, 1.0], dtype=torch.float32)

        return {
            "ct": ct,
            "xray": xray,
            "clinical": clinical,
            "label": torch.tensor(label, dtype=torch.long),
            "id": str(row["sample_id"]),
            "modality_mask": mask,
        }


def collate_lungmm(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack tensors; keep ids as a list of strings."""
    return {
        "ct": torch.stack([b["ct"] for b in batch], dim=0),
        "xray": torch.stack([b["xray"] for b in batch], dim=0),
        "clinical": torch.stack([b["clinical"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "id": [b["id"] for b in batch],
        "modality_mask": torch.stack([b["modality_mask"] for b in batch], dim=0),
    }
