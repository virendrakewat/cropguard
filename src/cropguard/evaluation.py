"""Model evaluation: predictions, per-class metrics and confusion analysis."""

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def collect_labels(dataset):
    """Return all integer labels of a dataset in iteration order."""
    batches = [np.asarray(labels) for _, labels in dataset]
    if not batches:
        raise ValueError("The dataset is empty")
    return np.concatenate(batches)


def predict_probabilities(model, dataset):
    """Return class probabilities for every image, in dataset order."""
    return model.predict(dataset, verbose=0)


def validate_predictions(y_true, y_pred, class_count):
    """Raise ValueError unless labels and predictions are aligned and in range."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Labels and predictions must be 1-dimensional")
    if len(y_true) == 0:
        raise ValueError("No samples to evaluate")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: {len(y_true)} labels vs {len(y_pred)} predictions"
        )
    for name, values in (("labels", y_true), ("predictions", y_pred)):
        if values.min() < 0 or values.max() >= class_count:
            raise ValueError(f"{name} contain values outside 0..{class_count - 1}")
    return y_true, y_pred


def build_metrics_table(y_true, y_pred, class_names):
    """Per-class precision, recall, F1 and support as a DataFrame."""
    y_true, y_pred = validate_predictions(y_true, y_pred, len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    return pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=pd.Index(class_names, name="class"),
    )


def summarize_scores(y_true, y_pred, class_count):
    """Overall accuracy plus macro and weighted F1 scores."""
    y_true, y_pred = validate_predictions(y_true, y_pred, class_count)
    labels = list(range(class_count))
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels,
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels,
                                      average="weighted", zero_division=0)),
    }


def build_confusion_matrix(y_true, y_pred, class_count):
    """Confusion matrix with rows as true classes and columns as predictions."""
    y_true, y_pred = validate_predictions(y_true, y_pred, class_count)
    return confusion_matrix(y_true, y_pred, labels=list(range(class_count)))


def most_confused_pairs(matrix, class_names, top=5):
    """List the largest off-diagonal confusions with their share of the true class."""
    matrix = np.asarray(matrix)
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    row_totals = matrix.sum(axis=1)
    rows = []
    for true_index, predicted_index in zip(*np.nonzero(off_diagonal)):
        count = int(off_diagonal[true_index, predicted_index])
        rows.append({
            "true_class": class_names[true_index],
            "predicted_class": class_names[predicted_index],
            "count": count,
            "share_of_true_class": count / row_totals[true_index],
        })
    table = pd.DataFrame(
        rows, columns=["true_class", "predicted_class", "count", "share_of_true_class"]
    )
    return table.sort_values("count", ascending=False).head(top).reset_index(drop=True)


def evaluate_model(model, dataset, class_names):
    """Predict on a dataset and return scores, per-class table and confusion matrix."""
    y_true = collect_labels(dataset)
    y_pred = predict_probabilities(model, dataset).argmax(axis=1)
    class_count = len(class_names)
    return (
        summarize_scores(y_true, y_pred, class_count),
        build_metrics_table(y_true, y_pred, class_names),
        build_confusion_matrix(y_true, y_pred, class_count),
    )


def compare_f1(baseline_table, candidate_table):
    """Side-by-side per-class F1 of two models with the change and class support."""
    if not baseline_table.index.equals(candidate_table.index):
        raise ValueError("Both tables must have the same classes in the same order")
    comparison = pd.DataFrame({
        "support": baseline_table["support"],
        "f1_baseline": baseline_table["f1"],
        "f1_candidate": candidate_table["f1"],
    })
    comparison["f1_change"] = comparison["f1_candidate"] - comparison["f1_baseline"]
    return comparison
