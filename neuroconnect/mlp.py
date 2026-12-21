"""Improved MLP (``MLP_v2``): feature selection, regularisation and seed ensembling.

The baseline ``MLP`` feeds all 19,900 standardised Fisher-z edges into a 128-64-1
network. With only ~600 training samples that is a heavily over-parameterised
problem (~2.5M weights), so ``MLP_v2`` changes the following, all fitted on the
training split only (no leakage into validation or test):

* univariate feature selection (top-k edges by absolute Welch t-statistic),
* L2 weight decay, batch normalisation, Gaussian input noise and dropout,
* class-balanced loss weights,
* early stopping on validation AUC plus learning-rate decay on plateau,
* an ensemble of several seeds whose probabilities are averaged,
* optional extra training samples (time-series crops, see ``augment.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MLPv2Config:
    top_k: int = 2000
    hidden: tuple[int, ...] = (64, 32)
    dropout: float = 0.5
    l2: float = 1e-3
    input_noise: float = 0.3
    learning_rate: float = 5e-4
    n_members: int = 5
    epochs: int = 150
    batch_size: int = 32
    patience: int = 20


def select_top_k_edges(features: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Return sorted indices of the ``k`` edges with the largest |Welch t| between classes.

    ``features`` and ``y`` must be the training split only.
    """
    k = int(min(k, features.shape[1]))
    a, b = features[y == 1], features[y == 0]
    var_a = a.var(axis=0, ddof=1) / len(a)
    var_b = b.var(axis=0, ddof=1) / len(b)
    t = (a.mean(axis=0) - b.mean(axis=0)) / np.sqrt(var_a + var_b + 1e-12)
    return np.sort(np.argsort(-np.abs(t))[:k])


def build_mlp_v2(tf, input_dim: int, cfg: MLPv2Config):
    layers = tf.keras.layers
    reg = tf.keras.regularizers.l2(cfg.l2)
    stack = [layers.Input((input_dim,)), layers.GaussianNoise(cfg.input_noise)]
    for units in cfg.hidden:
        stack += [
            layers.Dense(units, kernel_regularizer=reg, use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Dropout(cfg.dropout),
        ]
    stack.append(layers.Dense(1, activation="sigmoid"))
    return tf.keras.Sequential(stack)


def fit_predict_ensemble(
    tf,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    seed: int,
    cfg: MLPv2Config = MLPv2Config(),
    models_dir: Path | None = None,
    name: str = "MLP_v2",
    history_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Train ``cfg.n_members`` networks; return mean ``(val_scores, test_scores)``."""
    n_pos, n_neg = int((y_fit == 1).sum()), int((y_fit == 0).sum())
    class_weight = {0: len(y_fit) / (2 * n_neg), 1: len(y_fit) / (2 * n_pos)}

    val_scores, test_scores = [], []
    for i in range(cfg.n_members):
        tf.keras.utils.set_random_seed(seed + i)
        model = build_mlp_v2(tf, x_fit.shape[1], cfg)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(cfg.learning_rate),
            loss="binary_crossentropy",
            metrics=[tf.keras.metrics.AUC(name="auc")],
        )
        history = model.fit(
            x_fit,
            y_fit,
            validation_data=(x_val, y_val),
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            class_weight=class_weight,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_auc",
                    mode="max",
                    patience=cfg.patience,
                    restore_best_weights=True,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=7, min_lr=1e-5
                ),
            ],
            verbose=0,
        )
        if i == 0 and history_path is not None:
            pd.DataFrame(history.history).to_csv(history_path, index=False)
        if models_dir is not None:
            model.save(models_dir / f"{name}_{i}.keras")
        val_scores.append(model.predict(x_val, verbose=0).ravel())
        test_scores.append(model.predict(x_test, verbose=0).ravel())
        tf.keras.backend.clear_session()

    return np.mean(val_scores, axis=0), np.mean(test_scores, axis=0)


def train_mlp_v2(
    tf,
    features: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    seed: int,
    models_dir: Path,
    results_dir: Path,
    cfg: MLPv2Config = MLPv2Config(),
    name: str = "MLP_v2",
    aug: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select edges on the training split, train the ensemble, return ``(test, val)`` scores.

    Saves each member as ``<name>_<i>.keras``, the selected edge indices as
    ``<name>_edges.npy`` and the first member's history as ``<name>_history.csv``.
    ``aug`` is an optional ``(features, labels)`` pair of extra training rows (already
    preprocessed like ``features``) belonging to training subjects only.
    """
    edges = select_top_k_edges(features[tr], y[tr], cfg.top_k)
    np.save(models_dir / f"{name}_edges.npy", edges)
    x = features[:, edges]
    x_fit, y_fit = x[tr], y[tr]
    if aug is not None:
        x_fit = np.vstack([x_fit, aug[0][:, edges]])
        y_fit = np.concatenate([y_fit, aug[1]])

    val_scores, test_scores = fit_predict_ensemble(
        tf,
        x_fit,
        y_fit,
        x[va],
        y[va],
        x[te],
        seed,
        cfg,
        models_dir=models_dir,
        name=name,
        history_path=results_dir / f"{name}_history.csv",
    )
    return test_scores, val_scores
