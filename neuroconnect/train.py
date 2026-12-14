"""Train baseline and neural models on ABIDE I CC200 connectivity features."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from neuroconnect.config import (
    DATASET_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    ROI_COUNT,
    ensure_dirs,
)
from neuroconnect.features import extract_upper_triangle


def _safe_rate(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def _build_mlp(tf, input_dim: int, dropout: float):
    layers = tf.keras.layers
    return tf.keras.Sequential(
        [
            layers.Input((input_dim,)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(64, activation="relu"),
            layers.Dropout(dropout),
            layers.Dense(1, activation="sigmoid"),
        ]
    )


def _build_cnn(tf, n_rois: int = ROI_COUNT):
    layers = tf.keras.layers
    return tf.keras.Sequential(
        [
            layers.Input((n_rois, n_rois, 1)),
            layers.Conv2D(16, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(32, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.GlobalAveragePooling2D(),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(1, activation="sigmoid"),
        ]
    )


def run_train(
    dataset_path: Path = DATASET_PATH,
    results_dir: Path = RESULTS_DIR,
    models_dir: Path = MODELS_DIR,
    seed: int = RANDOM_SEED,
    epochs: int = 100,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Train Dummy, SVM, MLP, MLP_no_dropout, PCA_MLP, and CNN models."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    ensure_dirs(results_dir, models_dir)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {dataset_path}. Run 'neuroconnect prepare' first."
        )

    data = np.load(dataset_path)
    X, y = data["X"], data["y"]
    tr, va, te = data["train"], data["val"], data["test"]

    raw_edges = extract_upper_triangle(X)
    scaler = StandardScaler().fit(raw_edges[tr])
    features = scaler.transform(raw_edges).astype(np.float32)

    n_components = min(128, len(tr) - 1, features.shape[1])
    pca = PCA(n_components=n_components, random_state=seed).fit(features[tr])
    pca_features = pca.transform(features).astype(np.float32)

    joblib.dump(scaler, models_dir / "scaler.joblib")
    joblib.dump(pca, models_dir / "pca.joblib")

    metrics: list[dict] = []
    predictions: dict[str, np.ndarray] = {"index": te, "label": y[te]}

    def record(name: str, score: np.ndarray) -> None:
        scores = np.asarray(score).ravel()
        preds = (scores >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], preds, labels=[0, 1]).ravel()
        metrics.append(
            {
                "model": name,
                "auc": float(roc_auc_score(y[te], scores)),
                "macro_f1": float(f1_score(y[te], preds, average="macro")),
                "accuracy": float(accuracy_score(y[te], preds)),
                "sensitivity": _safe_rate(tp, tp + fn),
                "specificity": _safe_rate(tn, tn + fp),
            }
        )
        predictions[name] = scores
        pd.DataFrame(metrics).to_csv(results_dir / "metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(results_dir / "predictions.csv", index=False)

    classical_models = [
        ("Dummy", DummyClassifier(strategy="prior")),
        ("SVM", SVC(probability=True, random_state=seed)),
    ]
    for name, model in classical_models:
        model.fit(features[tr], y[tr])
        record(name, model.predict_proba(features[te])[:, 1])
        joblib.dump(model, models_dir / f"{name}.joblib")

    neural_models = [
        ("MLP", _build_mlp(tf, features.shape[1], dropout=0.5), features),
        ("MLP_no_dropout", _build_mlp(tf, features.shape[1], dropout=0.0), features),
        ("PCA_MLP", _build_mlp(tf, pca_features.shape[1], dropout=0.5), pca_features),
        ("CNN", _build_cnn(tf, n_rois=X.shape[1]), X[..., None]),
    ]
    for name, model, model_features in neural_models:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(0.001),
            loss="binary_crossentropy",
            metrics=[tf.keras.metrics.AUC(name="auc")],
        )
        history = model.fit(
            model_features[tr],
            y[tr],
            validation_data=(model_features[va], y[va]),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=10, restore_best_weights=True
                )
            ],
            verbose=2,
        )
        pd.DataFrame(history.history).to_csv(
            results_dir / f"{name}_history.csv", index=False
        )
        model.save(models_dir / f"{name}.keras")
        record(name, model.predict(model_features[te], verbose=0))

    metrics_df = pd.DataFrame(metrics)
    print(metrics_df.to_string(index=False))
    return metrics_df


if __name__ == "__main__":
    run_train()
