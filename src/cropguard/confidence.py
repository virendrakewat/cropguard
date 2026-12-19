"""Confidence analysis: softmax confidence, threshold tables and threshold choice."""

import numpy as np
import pandas as pd

from cropguard.evaluation import collect_labels, predict_probabilities


def collect_confidences(model, dataset):
    """Return confidences, predicted classes and true labels for a dataset."""
    labels = collect_labels(dataset)
    probabilities = np.asarray(predict_probabilities(model, dataset))
    if probabilities.ndim != 2 or len(probabilities) != len(labels):
        raise ValueError("Probabilities must be a 2-D array aligned with the labels")
    return probabilities.max(axis=1), probabilities.argmax(axis=1), labels


def build_threshold_table(confidences, correct, thresholds):
    """Coverage and accuracy on answered images for each confidence threshold."""
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    if confidences.ndim != 1 or confidences.shape != correct.shape or len(confidences) == 0:
        raise ValueError("confidences and correct must be non-empty 1-D arrays of equal length")
    thresholds = np.asarray(thresholds, dtype=float)
    if thresholds.size == 0 or thresholds.min() < 0.0 or thresholds.max() > 1.0:
        raise ValueError("thresholds must be a non-empty list of values in [0, 1]")
    wrong_total = int((~correct).sum())
    correct_total = int(correct.sum())
    rows = []
    for threshold in thresholds:
        answered = confidences >= threshold
        rows.append({
            "threshold": float(threshold),
            "coverage": float(answered.mean()),
            "answered_accuracy": float(correct[answered].mean()) if answered.any() else np.nan,
            "rejected": int((~answered).sum()),
            "wrong_rejected_share": (
                float(((~answered) & ~correct).sum() / wrong_total) if wrong_total else np.nan
            ),
            "correct_rejected_share": (
                float(((~answered) & correct).sum() / correct_total) if correct_total else np.nan
            ),
        })
    return pd.DataFrame(rows)


def choose_threshold(table, target_accuracy):
    """Return the lowest threshold whose answered accuracy reaches the target."""
    if not 0.0 < target_accuracy <= 1.0:
        raise ValueError("target_accuracy must be in (0, 1]")
    eligible = table[table["answered_accuracy"] >= target_accuracy]
    if eligible.empty:
        raise ValueError(f"No threshold reaches answered accuracy {target_accuracy}")
    return float(eligible["threshold"].min())
