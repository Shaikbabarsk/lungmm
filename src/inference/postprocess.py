"""Map model outputs to UI-friendly result payloads."""

from __future__ import annotations

from typing import Any

from src.utils.constants import CLASS_NAMES, DISCLAIMER, ID_TO_CLASS

# Below this top-class probability, UI should show an "uncertain" academic note.
DEFAULT_CONFIDENCE_THRESHOLD = 0.50


def postprocess_prediction(
    probs: list[float] | tuple[float, ...],
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Build the Result dict consumed by Streamlit pages."""
    if len(probs) != len(class_names):
        raise ValueError(f"Expected {len(class_names)} probs, got {len(probs)}")

    pred_id = int(max(range(len(probs)), key=lambda i: probs[i]))
    label = ID_TO_CLASS.get(pred_id, class_names[pred_id])
    confidence = float(probs[pred_id])
    prob_map = {name: float(probs[i]) for i, name in enumerate(class_names)}
    uncertain = confidence < confidence_threshold

    cancer_flag = label == "malignant"
    if label == "malignant":
        banner = "Cancer Detected"
        tone = "danger"
    elif label == "benign":
        banner = "Benign nodule suspected"
        tone = "warning"
    else:
        banner = "No Cancer Detected"
        tone = "success"

    return {
        "label": label.capitalize() if label != "normal" else "Normal",
        "label_key": label,
        "confidence": confidence,
        "confidence_pct": round(confidence * 100.0, 1),
        "probs": prob_map,
        "cancer_flag": cancer_flag,
        "banner": banner,
        "tone": tone,
        "uncertain": uncertain,
        "confidence_threshold": confidence_threshold,
        "disclaimer": DISCLAIMER,
    }
