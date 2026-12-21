"""Leakage-safe feature preprocessing shared by ``train`` and ``cv``."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from neuroconnect.harmonize import SiteHarmonizer


def fit_transform_features(
    raw_edges: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    sites=None,
    aug_tr: np.ndarray | None = None,
):
    """Fit preprocessing on the training subjects ``tr`` and transform everything.

    Args:
        raw_edges: ``(n_subjects, n_edges)`` Fisher-z edge features.
        y: labels (used only to protect the diagnosis effect during harmonisation).
        tr: training subject indices; the only rows statistics are fitted on.
        sites: optional per-subject site labels; enables site harmonisation.
        aug_tr: optional ``(len(tr), K, n_edges)`` crops of the training subjects.

    Returns:
        ``(features, aug_features, labels_for_aug)`` where ``features`` is float32
        ``(n_subjects, n_edges)``; ``aug_features`` is ``(len(tr)*K, n_edges)`` or ``None``;
        ``labels_for_aug`` is ``y[tr]`` repeated K times (or ``None``).
    """
    X = np.asarray(raw_edges)
    sites = None if sites is None else np.asarray(sites)
    aug = aug_y = None
    if aug_tr is not None:
        k = aug_tr.shape[1]
        aug = aug_tr.reshape(-1, aug_tr.shape[2]).astype(np.float32)
        aug_y = np.repeat(y[tr], k)

    if sites is not None:
        harmonizer = SiteHarmonizer().fit(X[tr], sites[tr], y[tr])
        X = harmonizer.transform(X, sites)
        if aug is not None:
            aug = harmonizer.transform(aug, np.repeat(sites[tr], aug_tr.shape[1]))

    scaler = StandardScaler().fit(X[tr])
    features = scaler.transform(X).astype(np.float32)
    if aug is not None:
        aug = scaler.transform(aug).astype(np.float32)
    return features, aug, aug_y
