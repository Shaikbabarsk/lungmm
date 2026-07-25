"""Classification metrics for validation / test."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.utils.constants import CLASS_NAMES


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    y_prob: np.ndarray | None = None,
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Return accuracy, macro-F1, per-class scores, confusion matrix, optional AUC."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(class_names)))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=list(class_names),
            zero_division=0,
        ),
    }

    if y_prob is not None:
        probs = np.asarray(y_prob)
        try:
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels)
            )
        except ValueError:
            metrics["roc_auc_ovr_macro"] = None

        # False positive rate for predicting malignant (class 1) among non-malignant.
        malignant_id = class_names.index("malignant") if "malignant" in class_names else 1
        non_mal = y_true != malignant_id
        if non_mal.any():
            fp = ((y_pred == malignant_id) & non_mal).sum()
            metrics["malignant_false_positive_rate"] = float(fp / non_mal.sum())
        else:
            metrics["malignant_false_positive_rate"] = None

    return metrics
