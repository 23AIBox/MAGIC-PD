from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, auc, precision_recall_curve, roc_curve

EPS = 1e-8


def compute_auc(y_true: Iterable[int], y_score: Iterable[float]) -> float:

    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, np.asarray(y_score))
    return float(auc(fpr, tpr))


def compute_pr_auc(y_true: Iterable[int], y_score: Iterable[float]) -> float:

    precision, recall, _ = precision_recall_curve(np.asarray(y_true), np.asarray(y_score))
    return float(auc(recall, precision))


def best_f1(y_true: Iterable[int], y_score: Iterable[float]) -> Tuple[float, float]:

    precision, recall, thresholds = precision_recall_curve(np.asarray(y_true), np.asarray(y_score))
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + EPS)
    index = int(np.argmax(f1_scores))
    return float(f1_scores[index]), float(thresholds[index])


def compute_f1(
    y_true: Iterable[int], y_score: Iterable[float], threshold: Optional[float] = None
) -> float:

    if threshold is None:
        return best_f1(y_true, y_score)[0]
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tp = float(np.sum((y_pred == 1) & (np.asarray(y_true) == 1)))
    fp = float(np.sum((y_pred == 1) & (np.asarray(y_true) == 0)))
    fn = float(np.sum((y_pred == 0) & (np.asarray(y_true) == 1)))
    return float(2 * tp / (2 * tp + fp + fn + EPS))


def sensitivity_at_specificity(
    y_true: Iterable[int], y_score: Iterable[float], target_specificity: float = 0.95
) -> float:

    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(y_true, np.asarray(y_score))
    specificity = 1 - fpr

    order = np.argsort(specificity)
    spec_sorted = specificity[order]
    tpr_sorted = tpr[order]

    uniq_spec, inverse = np.unique(spec_sorted, return_inverse=True)
    tpr_max = np.full_like(uniq_spec, -np.inf)
    np.maximum.at(tpr_max, inverse, tpr_sorted)

    if target_specificity < uniq_spec.min() or target_specificity > uniq_spec.max():
        return float("nan")
    return float(np.interp(target_specificity, uniq_spec, tpr_max))


def calculate_metrics(
    y_pred_proba: Iterable[float], y_true: Iterable[int], detailed: bool = True
) -> Dict[str, float]:

    y_pred_proba = np.asarray(y_pred_proba)
    y_true = np.asarray(y_true)

    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    metrics = {
        "ROC-AUC": float(auc(fpr, tpr)),
        "PR-AUC": compute_pr_auc(y_true, y_pred_proba),
    }

    if not detailed:
        return metrics

    f1, f1_threshold = best_f1(y_true, y_pred_proba)
    metrics.update(
        {
            "F1-score": f1,
            "F1-threshold": f1_threshold,
            "Sens@95%Spec": sensitivity_at_specificity(y_true, y_pred_proba),
            "Average_Precision": float(average_precision_score(y_true, y_pred_proba)),
        }
    )
    return metrics


def bootstrap_confidence_interval(
    y_pred_proba: Iterable[float],
    y_true: Iterable[int],
    n_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    random_seed: Optional[int] = None,
    detailed: bool = True,
    metrics: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Dict[str, object]]:

    y_pred_proba = np.asarray(y_pred_proba)
    y_true = np.asarray(y_true)

    original = calculate_metrics(y_pred_proba, y_true, detailed=detailed)
    keys = metrics if metrics is not None else tuple(original.keys())

    rng = np.random.RandomState(random_seed)
    n_samples = len(y_true)
    samples = {key: [] for key in keys}

    for _ in range(n_bootstraps):
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        resampled = calculate_metrics(y_pred_proba[indices], y_true[indices], detailed=detailed)
        for key in keys:
            samples[key].append(resampled[key])

    alpha = (1.0 - confidence_level) / 2.0
    results = {}
    for key in keys:
        values = np.asarray(samples[key], dtype=float)
        values = values[~np.isnan(values)]
        if values.size == 0:
            continue
        results[key] = {
            "point_estimate": original[key],
            "confidence_interval": (
                float(np.percentile(values, alpha * 100)),
                float(np.percentile(values, (1 - alpha) * 100)),
            ),
        }
    return results
