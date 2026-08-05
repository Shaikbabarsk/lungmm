"""Map model outputs to UI-friendly result payloads."""

from __future__ import annotations

from typing import Any

from src.utils.constants import CLASS_NAMES, DISCLAIMER, ID_TO_CLASS

# Below this top-class probability, UI should show an "uncertain" academic note.
DEFAULT_CONFIDENCE_THRESHOLD = 0.50

# Malignant-prob bands → Stage I–IV (academic demo; not supervised staging labels).
_STAGE_BANDS: tuple[tuple[float, str], ...] = (
    (0.60, "Stage I"),
    (0.75, "Stage II"),
    (0.90, "Stage III"),
)


def derive_diagram_outcomes(
    *,
    label_key: str,
    probs: dict[str, float],
) -> dict[str, Any]:
    """Derive architecture-slide outputs from the 3-class disease head.

    Detection / staging / risk are mapped from Benign|Malignant|Normal probs
    because the training set has no Stage I–IV labels.
    """
    key = (label_key or "").lower().strip()
    malignant_prob = float(probs.get("malignant", 0.0))
    cancer = key == "malignant"

    detection = "Cancer" if cancer else "No Cancer"
    if not cancer:
        staging = "N/A"
    else:
        staging = "Stage IV"
        for upper, name in _STAGE_BANDS:
            if malignant_prob < upper:
                staging = name
                break

    risk_pct = round(malignant_prob * 100.0, 1)
    return {
        "detection": detection,
        "staging": staging,
        "risk_score": risk_pct,
        "risk_pct": risk_pct,
    }


def outcomes_from_visit(
    *,
    label: str | None,
    probs: dict[str, Any] | None,
    confidence: float | None = None,
    banner: str | None = None,
    uncertain: Any = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    checkpoint: str | None = None,
) -> dict[str, Any]:
    """Rebuild a full Result dict (incl. diagram outcomes) from a saved visit."""
    label_key = (label or "").lower().strip() or "normal"
    prob_map = {str(k).lower(): float(v) for k, v in (probs or {}).items()}
    for name in CLASS_NAMES:
        prob_map.setdefault(name, 0.0)

    conf = float(confidence) if confidence is not None else float(prob_map.get(label_key, 0.0))
    if label_key == "malignant":
        tone = "danger"
        default_banner = "Cancer Detected"
    elif label_key == "benign":
        tone = "warning"
        default_banner = "Benign nodule suspected"
    else:
        tone = "success"
        default_banner = "No Cancer Detected"

    pretty = {"malignant": "Malignant", "benign": "Benign", "normal": "Normal"}
    outcomes = derive_diagram_outcomes(label_key=label_key, probs=prob_map)
    return {
        "label": pretty.get(label_key, label_key.capitalize()),
        "label_key": label_key,
        "confidence": conf,
        "confidence_pct": round(conf * 100.0, 1),
        "probs": prob_map,
        "cancer_flag": label_key == "malignant",
        "banner": banner or default_banner,
        "tone": tone,
        "uncertain": bool(uncertain) if uncertain is not None else conf < confidence_threshold,
        "confidence_threshold": confidence_threshold,
        "disclaimer": DISCLAIMER,
        "checkpoint": checkpoint,
        **outcomes,
    }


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

    outcomes = derive_diagram_outcomes(label_key=label, probs=prob_map)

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
        **outcomes,
    }
