"""Load checkpoint and run single-sample multimodal prediction."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.data.clinical import ClinicalEncoder
from src.data.transforms import build_image_transforms, empty_image_tensor
from src.fusion import MultimodalLungModel
from src.inference.postprocess import postprocess_prediction
from src.utils.config import load_config
from src.utils.constants import CLINICAL_FEATURE_NAMES, DISCLAIMER
from src.utils.paths import project_root, resolve_path


class Predictor:
    """Inference entrypoint used by the Streamlit UI."""

    def __init__(
        self,
        *,
        config_path: str | Path = "configs/default.yaml",
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
    ) -> None:
        self.cfg = load_config(config_path)
        self.device = torch.device(device)
        self.image_size = int(self.cfg.data.image_size)
        self.transform = build_image_transforms(self.image_size, train=False)

        ckpt = resolve_path(checkpoint_path or self.cfg.infer.checkpoint)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt}. Train first with scripts/train.py"
            )

        processed = resolve_path(self.cfg.paths.data_processed)
        encoder_path = processed / "clinical_encoder.joblib"
        if not encoder_path.exists():
            raise FileNotFoundError(
                f"Clinical encoder missing: {encoder_path}. Run scripts/prepare_data.py first"
            )
        self.clinical_encoder = ClinicalEncoder.load(encoder_path)

        self.model = MultimodalLungModel.from_config(self.cfg, pretrained=False)
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.checkpoint_path = ckpt

    def _load_image(self, source: Any) -> Image.Image:
        if source is None:
            raise ValueError("Image source is required")
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        if isinstance(source, (bytes, bytearray)):
            return Image.open(io.BytesIO(source)).convert("RGB")
        if hasattr(source, "read"):
            data = source.read()
            if hasattr(source, "seek"):
                try:
                    source.seek(0)
                except Exception:
                    pass
            return Image.open(io.BytesIO(data)).convert("RGB")
        path = Path(source)
        return Image.open(path).convert("RGB")

    def _clinical_tensor(self, clinical: dict[str, Any] | None) -> torch.Tensor:
        values = {name: (clinical or {}).get(name) for name in CLINICAL_FEATURE_NAMES}
        # Empty / None → NaN so imputer fills train medians
        cleaned = {}
        for k, v in values.items():
            if v is None or v == "":
                cleaned[k] = float("nan")
            else:
                cleaned[k] = float(v)
        vec = self.clinical_encoder.transform_row(cleaned)
        return torch.from_numpy(vec).float()

    @torch.no_grad()
    def predict(
        self,
        ct_source: Any,
        xray_source: Any | None = None,
        clinical: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            ct_img = self._load_image(ct_source)
        except Exception as exc:
            raise ValueError(
                "Could not read CT image. Use a valid JPG/PNG file."
            ) from exc

        ct = self.transform(ct_img).unsqueeze(0)
        xray_optional = bool(self.cfg.infer.get("xray_optional", False))
        mask = [1.0, 0.0, 1.0]
        if xray_source is not None:
            try:
                xray_img = self._load_image(xray_source)
                xray = self.transform(xray_img).unsqueeze(0)
                mask[1] = 1.0
            except Exception as exc:
                raise ValueError(
                    "Could not read X-ray image. Use a valid JPG/PNG file."
                ) from exc
        elif xray_optional:
            xray = empty_image_tensor(self.image_size).unsqueeze(0)
        else:
            raise ValueError("X-ray image is required.")

        clinical_t = self._clinical_tensor(clinical).unsqueeze(0)
        modality_mask = torch.tensor([mask], dtype=torch.float32)

        out = self.model(
            ct.to(self.device),
            xray.to(self.device),
            clinical_t.to(self.device),
            modality_mask=modality_mask.to(self.device),
        )
        probs = out["probs"][0].detach().cpu().tolist()
        threshold = float(self.cfg.infer.get("confidence_threshold", 0.50))
        result = postprocess_prediction(probs, confidence_threshold=threshold)
        try:
            result["checkpoint"] = str(self.checkpoint_path.relative_to(project_root()))
        except ValueError:
            result["checkpoint"] = self.checkpoint_path.name
        result["modalities_used"] = {
            "ct": True,
            "xray": bool(mask[1]),
            "clinical": True,
        }
        result["disclaimer"] = DISCLAIMER
        return result


def get_default_predictor() -> Predictor:
    """Factory used by UI (project-root aware)."""
    # Ensure relative paths resolve from repo root even if cwd differs.
    root = project_root()
    return Predictor(
        config_path=root / "configs" / "default.yaml",
        checkpoint_path=root / "artifacts" / "checkpoints" / "best.pt",
        device="cpu",
    )
