"""Binary metrics and confidence intervals that resample whole patients."""
import numpy as np
from sklearn.metrics import (
    auc, average_precision_score, confusion_matrix, log_loss,
    precision_recall_curve, roc_auc_score,
)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def binary_metrics(labels, scores, threshold):
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if (not len(labels) or len(labels) != len(scores)
            or not set(np.unique(labels)).issubset({0, 1})
            or not np.isfinite(threshold) or not 0 <= threshold <= 1
            or not np.isfinite(scores).all()
            or not ((scores >= 0) & (scores <= 1)).all()):
        raise ValueError("Invalid binary evaluation inputs")
    labels = labels.astype(int)
    prediction = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    both = len(np.unique(labels)) == 2
    precision, recall, _ = precision_recall_curve(labels, scores) if both else ([], [], [])
    return {
        "accuracy": float(np.mean(labels == prediction)),
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, tn + fp),
        "false_negative_rate": ratio(fn, tp + fn),
        "roc_auc": float(roc_auc_score(labels, scores)) if both else None,
        "average_precision": float(average_precision_score(labels, scores)) if both else None,
        "pr_auc_trapezoidal": float(auc(recall, precision)) if both else None,
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
        "brier": float(np.mean((scores - labels) ** 2)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def patient_bootstrap(labels, scores, patients, threshold, replicates=1000, seed=2026):
    labels, scores, patients = map(np.asarray, (labels, scores, patients))
    unique = np.unique(patients)
    if len(unique) < 2 or len(patients) != len(labels) or len(scores) != len(labels):
        raise ValueError("Confidence intervals require at least two patient groups")
    indices = [np.flatnonzero(patients == patient) for patient in unique]
    rng = np.random.default_rng(seed)
    values = {}
    for _ in range(replicates):
        sample = np.concatenate([indices[i] for i in rng.integers(0, len(unique), len(unique))])
        metrics = binary_metrics(labels[sample], scores[sample], threshold)
        for key, value in metrics.items():
            if key not in {"tn", "fp", "fn", "tp"} and value is not None:
                values.setdefault(key, []).append(value)
    return {
        key: {"lower": float(np.quantile(value, 0.025)),
              "upper": float(np.quantile(value, 0.975)),
              "valid_replicates": len(value)}
        for key, value in values.items()
    }
