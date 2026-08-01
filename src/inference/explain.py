"""Grad-CAM style heatmap for CNN image branches."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _find_last_conv(module: torch.nn.Module) -> torch.nn.Module | None:
    last = None
    for m in module.modules():
        if isinstance(m, torch.nn.Conv2d):
            last = m
    return last


def gradcam_overlay(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    *,
    branch: str = "ct",
    target_class: int | None = None,
    clinical: torch.Tensor | None = None,
    xray: torch.Tensor | None = None,
    modality_mask: torch.Tensor | None = None,
) -> Image.Image | None:
    """Return RGB overlay for CT or X-ray branch, or None on failure.

    ``image_tensor`` shape ``[1, 3, H, W]`` (normalized). Uses the last Conv2d
    in the selected encoder backbone.
    """
    try:
        encoder = model.ct_encoder if branch == "ct" else model.xray_encoder
        target_layer = _find_last_conv(encoder.backbone)
        if target_layer is None:
            return None

        activations: dict[str, torch.Tensor] = {}
        gradients: dict[str, torch.Tensor] = {}

        def fwd_hook(_m, _i, o):
            activations["value"] = o

        def bwd_hook(_m, _gi, go):
            gradients["value"] = go[0]

        h1 = target_layer.register_forward_hook(fwd_hook)
        h2 = target_layer.register_full_backward_hook(bwd_hook)

        model.zero_grad(set_to_none=True)
        model.train(False)
        # Need grads on activations
        for p in model.parameters():
            p.requires_grad_(False)
        for p in encoder.parameters():
            p.requires_grad_(True)

        device = image_tensor.device
        b = image_tensor.shape[0]
        if xray is None:
            xray = torch.zeros_like(image_tensor)
        if clinical is None:
            from src.utils.constants import CLINICAL_FEATURE_NAMES

            clinical = torch.zeros(b, len(CLINICAL_FEATURE_NAMES), device=device)
        if modality_mask is None:
            modality_mask = torch.ones(b, 3, device=device)
            if branch == "ct":
                modality_mask[:, 1] = 0
            else:
                modality_mask[:, 0] = 0

        ct = image_tensor if branch == "ct" else xray
        xr = xray if branch == "ct" else image_tensor
        out = model(ct, xr, clinical, modality_mask=modality_mask)
        logits = out["logits"]
        if target_class is None:
            target_class = int(logits.argmax(dim=-1)[0].item())
        score = logits[0, target_class]
        score.backward()

        acts = activations["value"][0]  # [C,H,W]
        grads = gradients["value"][0]
        weights = grads.mean(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * acts).sum(dim=0))
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        cam_up = F.interpolate(
            cam[None, None], size=image_tensor.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        heat = (cam_up.detach().cpu().numpy() * 255).astype(np.uint8)
        heat_img = Image.fromarray(heat).convert("L").resize((224, 224))
        # Simple red tint overlay on grayscale of input (denorm approx)
        base = image_tensor[0].detach().cpu()
        # undo rough imagenet norm for display
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        vis = (base * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        base_img = Image.fromarray((vis * 255).astype(np.uint8))
        heat_rgb = Image.merge("RGB", (heat_img, Image.new("L", heat_img.size), Image.new("L", heat_img.size)))
        overlay = Image.blend(base_img.convert("RGB"), heat_rgb, alpha=0.45)

        h1.remove()
        h2.remove()
        return overlay
    except Exception:
        return None


def explain_image(*args: Any, **kwargs: Any) -> Image.Image | None:
    """Public alias used by UI."""
    return gradcam_overlay(*args, **kwargs)
