"""Connectivity heatmaps, MLP gradient-times-input attribution, and connectogram."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neuroconnect.config import (
    CC200_COORDS_PATH,
    DATASET_PATH,
    MODELS_DIR,
    VIZ_DIR,
    ensure_dirs,
)
from neuroconnect.features import upper_triangle_indices


def run_visualize(
    dataset_path: Path = DATASET_PATH,
    models_dir: Path = MODELS_DIR,
    viz_dir: Path = VIZ_DIR,
    coords_path: Path = CC200_COORDS_PATH,
    top_k: int = 20,
) -> None:
    """Generate group connectivity differences, attribution plots, and connectograms."""
    import tensorflow as tf

    ensure_dirs(viz_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {dataset_path}. Run 'neuroconnect prepare' first."
        )

    scaler_path = models_dir / "scaler.joblib"
    model_path = models_dir / "MLP.keras"
    if not scaler_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            "Saved scaler or MLP model not found. Run 'neuroconnect train' first."
        )

    data = np.load(dataset_path)
    X, y = data["X"], data["y"]
    tr, va = data["train"], data["val"]
    n_rois = X.shape[1]
    row_idx, col_idx = upper_triangle_indices(n_rois)

    # Group summaries strictly use training participants only (Fisher-z mean difference).
    diff = X[tr[y[tr] == 1]].mean(axis=0) - X[tr[y[tr] == 0]].mean(axis=0)
    limit = max(float(np.abs(diff).max()), 1e-8)

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(diff, cmap="coolwarm", vmin=-limit, vmax=limit)
    fig.colorbar(image, ax=ax, label="Mean Fisher-z difference")
    ax.set(
        title="ASD minus control (training set)",
        xlabel="ROI index",
        ylabel="ROI index",
    )
    fig.savefig(viz_dir / "group_difference.png", dpi=160)
    plt.close(fig)

    # Gradient x input attribution relative to zero standardized input (training mean).
    scaler = joblib.load(scaler_path)
    model = tf.keras.models.load_model(model_path, compile=False)
    val_features = scaler.transform(X[va][:, row_idx, col_idx]).astype(np.float32)
    tensor = tf.convert_to_tensor(val_features)
    with tf.GradientTape() as tape:
        tape.watch(tensor)
        scores = model(tensor, training=False)
    gradients = tape.gradient(scores, tensor).numpy()
    importance = np.mean(np.abs(gradients * val_features), axis=0)

    top_idx = np.argsort(importance)[-top_k:][::-1]
    edges = pd.DataFrame(
        {
            "roi_a": row_idx[top_idx] + 1,
            "roi_b": col_idx[top_idx] + 1,
            "importance": importance[top_idx],
        }
    )
    edges.to_csv(viz_dir / "important_edges.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 7))
    labels = [f"{a}–{b}" for a, b in zip(edges["roi_a"], edges["roi_b"])][::-1]
    ax.barh(labels, edges["importance"][::-1])
    ax.set(
        xlabel="Mean absolute gradient × input",
        title="MLP attribution — validation set",
    )
    fig.tight_layout()
    fig.savefig(viz_dir / "importance.png", dpi=160)
    plt.close(fig)

    theta = np.linspace(0, 2 * np.pi, n_rois, endpoint=False)
    coords_2d = np.column_stack([np.cos(theta), np.sin(theta)])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(*coords_2d.T, s=8, color="gray")
    for i, j in zip(row_idx[top_idx], col_idx[top_idx]):
        ax.plot(*coords_2d[[i, j]].T, alpha=0.65)
    for node in np.unique(np.r_[row_idx[top_idx], col_idx[top_idx]]):
        ax.text(
            *(coords_2d[node] * 1.08),
            str(node + 1),
            fontsize=7,
            ha="center",
            va="center",
        )
    ax.set(aspect="equal", title=f"Top {top_k} attributed connections (ROI order)")
    ax.axis("off")
    fig.savefig(viz_dir / "connectogram.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Anatomical 3D visualization requires independently verified CC200 coordinates.
    if coords_path.exists():
        from nilearn import plotting

        coords_df = pd.read_csv(coords_path)
        if list(coords_df["roi"]) != list(range(1, n_rois + 1)):
            raise ValueError("ROI order mismatch in cc200_coordinates.csv.")
        xyz = coords_df[["x", "y", "z"]].to_numpy()
        if not np.isfinite(xyz).all():
            raise ValueError("Non-finite coordinates found in cc200_coordinates.csv.")
        adjacency = np.zeros((n_rois, n_rois))
        adjacency[row_idx[top_idx], col_idx[top_idx]] = importance[top_idx]
        adjacency += adjacency.T
        plotting.view_connectome(
            adjacency, xyz, edge_threshold=None, symmetric_cmap=False
        ).save_as_html(str(viz_dir / "brain.html"))
        print(f"Interactive 3D view saved to: {viz_dir / 'brain.html'}")
    else:
        print(f"3D anatomical view skipped: verified {coords_path} is required.")

    print(f"Visualization complete -> {viz_dir}")


if __name__ == "__main__":
    run_visualize()
