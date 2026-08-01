"""Full multimodal model: encoders → fusion → disease head."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.fusion.classifier import DiseaseClassifier
from src.fusion.fusion_layer import build_fusion
from src.fusion.multitask import MultiTaskHeads
from src.models.clinical_mlp import ClinicalMLPEncoder
from src.models.ct_cnn import CTCNNEncoder
from src.models.xray_cnn import XRayCNNEncoder
from src.utils.constants import CLINICAL_FEATURE_NAMES


class MultimodalLungModel(nn.Module):
    """Late-fusion model for CT + X-ray + clinical → 3-class logits."""

    def __init__(
        self,
        *,
        ct_backbone: str = "resnet18",
        xray_backbone: str = "resnet18",
        pretrained: bool = True,
        img_embed_dim: int = 256,
        clinical_embed_dim: int = 128,
        clinical_in_features: int = len(CLINICAL_FEATURE_NAMES),
        fusion: str = "concat",
        dropout: float = 0.3,
        num_classes: int = 3,
        enable_multitask: bool = False,
    ) -> None:
        super().__init__()
        self.ct_encoder = CTCNNEncoder(
            ct_backbone,
            pretrained=pretrained,
            embed_dim=img_embed_dim,
            dropout=dropout,
        )
        self.xray_encoder = XRayCNNEncoder(
            xray_backbone,
            pretrained=pretrained,
            embed_dim=img_embed_dim,
            dropout=dropout,
        )
        self.clinical_encoder = ClinicalMLPEncoder(
            clinical_in_features,
            embed_dim=clinical_embed_dim,
            dropout=dropout,
        )
        dims = (img_embed_dim, img_embed_dim, clinical_embed_dim)
        self.fusion = build_fusion(fusion, dims, dropout=dropout)
        self.classifier = DiseaseClassifier(
            self.fusion.out_dim,
            num_classes=num_classes,
            dropout=dropout,
        )
        self.num_classes = num_classes
        self.enable_multitask = enable_multitask
        self.multitask = MultiTaskHeads(self.fusion.out_dim) if enable_multitask else None

    def encode(
        self,
        ct: torch.Tensor,
        xray: torch.Tensor,
        clinical: torch.Tensor,
        modality_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_ct = self.ct_encoder(ct)
        z_xray = self.xray_encoder(xray)
        z_cli = self.clinical_encoder(clinical)

        if modality_mask is not None:
            z_ct = z_ct * modality_mask[:, 0:1]
            z_xray = z_xray * modality_mask[:, 1:2]
            z_cli = z_cli * modality_mask[:, 2:3]
        return z_ct, z_xray, z_cli

    def forward(
        self,
        ct: torch.Tensor,
        xray: torch.Tensor,
        clinical: torch.Tensor,
        modality_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_ct, z_xray, z_cli = self.encode(ct, xray, clinical, modality_mask)
        fused = self.fusion([z_ct, z_xray, z_cli])
        logits = self.classifier(fused)
        probs = F.softmax(logits, dim=-1)
        out = {
            "logits": logits,
            "probs": probs,
            "fused": fused,
            "z_ct": z_ct,
            "z_xray": z_xray,
            "z_cli": z_cli,
        }
        if self.multitask is not None:
            out.update(self.multitask(fused))
            # Convenience: cancer probability from detection head
            out["cancer_prob"] = torch.sigmoid(out["detection_logit"])
        return out

    @classmethod
    def from_config(cls, cfg: Any, *, pretrained: bool | None = None) -> MultimodalLungModel:
        clinical_feats = list(cfg.data.get("clinical_features", CLINICAL_FEATURE_NAMES))
        enable_mt = bool(cfg.model.get("enable_multitask", False))
        return cls(
            ct_backbone=str(cfg.model.ct_backbone),
            xray_backbone=str(cfg.model.xray_backbone),
            pretrained=bool(cfg.model.pretrained if pretrained is None else pretrained),
            img_embed_dim=int(cfg.model.img_embed_dim),
            clinical_embed_dim=int(cfg.model.clinical_embed_dim),
            clinical_in_features=len(clinical_feats),
            fusion=str(cfg.model.fusion),
            dropout=float(cfg.model.dropout),
            num_classes=int(cfg.model.num_classes),
            enable_multitask=enable_mt,
        )
