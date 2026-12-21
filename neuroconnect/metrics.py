"""Shared binary-classification metrics, threshold selection and paired tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import t as t_dist
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve


def best_threshold(
    y_true: np.ndarray, scores: np.ndarray, bounds: tuple[float, float] | None = None
) -> float:
    """Pick the decision threshold maximising Youden's J (sensitivity + specificity - 1).

    Intended to be fitted on a *validation* split. Ties are broken towards the
    threshold closest to 0.5. A sample is predicted positive when ``score >= threshold``.
    Falls back to 0.5 when the scores are constant or only one class is present.
    ``bounds`` clips the result (useful for probabilities: a small validation set can
    otherwise push the threshold to an extreme value that does not generalise).
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float).ravel()
    if len(np.unique(y)) < 2 or np.ptp(s) == 0:
        return 0.5
    fpr, tpr, thr = roc_curve(y, s)
    j = tpr - fpr
    j[~np.isfinite(thr)] = -np.inf
    best = np.flatnonzero(j == j.max())
    chosen = float(thr[best][np.argmin(np.abs(thr[best] - 0.5))])
    return float(np.clip(chosen, *bounds)) if bounds else chosen


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    """AUC (threshold free) plus macro-F1, accuracy, sensitivity, specificity at ``threshold``."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float).ravel()
    preds = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y, s)),
        "macro_f1": float(f1_score(y, preds, average="macro")),
        "accuracy": float(accuracy_score(y, preds)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
    }


def corrected_resampled_ttest(diffs: np.ndarray, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau-Bengio corrected paired t-test for scores from repeated cross-validation.

    ``diffs`` are per-fold score differences (model A - model B). Plain paired t-tests
    are over-confident here because folds share training data; the correction inflates
    the variance by ``n_test / n_train``. Returns ``(t, two-sided p)``.
    """
    d = np.asarray(diffs, dtype=float)
    k = len(d)
    if k < 2:
        return float("nan"), float("nan")
    var = d.var(ddof=1)
    mean = d.mean()
    if var == 0:
        return (0.0, 1.0) if mean == 0 else (float("inf"), 0.0)
    t = mean / np.sqrt((1.0 / k + n_test / n_train) * var)
    return float(t), float(2 * t_dist.sf(abs(t), k - 1))
