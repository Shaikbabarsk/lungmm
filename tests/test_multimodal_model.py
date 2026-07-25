"""Tests for encoders, fusion, and MultimodalLungModel forward shapes."""

from __future__ import annotations

import torch

from src.fusion import MultimodalLungModel
from src.fusion.fusion_layer import ConcatFusion
from src.models import ClinicalMLPEncoder, CTCNNEncoder, XRayCNNEncoder
from src.utils.config import load_config
from src.utils.constants import CLINICAL_FEATURE_NAMES
from src.utils.seed import set_seed


def test_encoder_output_dims():
    set_seed(0)
    ct = CTCNNEncoder("resnet18", pretrained=False, embed_dim=256)
    xray = XRayCNNEncoder("resnet18", pretrained=False, embed_dim=256)
    cli = ClinicalMLPEncoder(len(CLINICAL_FEATURE_NAMES), embed_dim=128)

    z_ct = ct(torch.randn(2, 3, 224, 224))
    z_xray = xray(torch.randn(2, 3, 224, 224))
    z_cli = cli(torch.randn(2, len(CLINICAL_FEATURE_NAMES)))

    assert z_ct.shape == (2, 256)
    assert z_xray.shape == (2, 256)
    assert z_cli.shape == (2, 128)


def test_concat_fusion_shape():
    fusion = ConcatFusion([256, 256, 128], dropout=0.0)
    out = fusion(
        [
            torch.randn(3, 256),
            torch.randn(3, 256),
            torch.randn(3, 128),
        ]
    )
    assert out.shape == (3, 256 + 256 + 128)


def test_multimodal_probs_sum_to_one():
    set_seed(1)
    cfg = load_config()
    model = MultimodalLungModel.from_config(cfg, pretrained=False)
    model.eval()

    b = 4
    out = model(
        torch.randn(b, 3, 224, 224),
        torch.randn(b, 3, 224, 224),
        torch.randn(b, len(CLINICAL_FEATURE_NAMES)),
    )
    assert out["logits"].shape == (b, 3)
    assert out["probs"].shape == (b, 3)
    assert torch.allclose(out["probs"].sum(dim=-1), torch.ones(b), atol=1e-5)


def test_ct_only_mask_zeros_xray_contribution():
    set_seed(2)
    model = MultimodalLungModel(
        pretrained=False,
        img_embed_dim=32,
        clinical_embed_dim=16,
        clinical_in_features=len(CLINICAL_FEATURE_NAMES),
        dropout=0.0,
    )
    model.eval()

    ct = torch.randn(2, 3, 224, 224)
    xray_a = torch.randn(2, 3, 224, 224)
    xray_b = torch.randn(2, 3, 224, 224)
    clinical = torch.randn(2, len(CLINICAL_FEATURE_NAMES))
    mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])

    with torch.no_grad():
        out_a = model(ct, xray_a, clinical, modality_mask=mask)
        out_b = model(ct, xray_b, clinical, modality_mask=mask)

    # With X-ray masked out, changing X-ray input should not change logits.
    assert torch.allclose(out_a["logits"], out_b["logits"], atol=1e-5)
    assert torch.allclose(out_a["z_xray"], torch.zeros_like(out_a["z_xray"]))
