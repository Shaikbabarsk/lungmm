"""Fusion layers and multimodal model wiring."""

from src.fusion.classifier import DiseaseClassifier
from src.fusion.fusion_layer import AttentionFusion, ConcatFusion, GatedFusion, build_fusion
from src.fusion.multimodal_model import MultimodalLungModel
from src.fusion.multitask import MultiTaskHeads

__all__ = [
    "AttentionFusion",
    "ConcatFusion",
    "DiseaseClassifier",
    "GatedFusion",
    "MultiTaskHeads",
    "MultimodalLungModel",
    "build_fusion",
]
