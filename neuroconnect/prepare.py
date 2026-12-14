"""Quality control, Fisher-z connectivity computation, and stratified dataset splitting."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from neuroconnect.config import (
    DATA_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    ensure_dirs,
)
from neuroconnect.download import fetch_abide_cc200
from neuroconnect.features import timeseries_to_fisher_z, validate_roi_timeseries


def run_prepare(
    data_dir: Path = DATA_DIR,
    output_dir: Path = PROCESSED_DIR,
    n_subjects: int | None = None,
    seed: int = RANDOM_SEED,
) -> Path:
    """Build the processed ABIDE I CC200 Fisher-z connectivity dataset."""
    ensure_dirs(output_dir)
    dataset = fetch_abide_cc200(data_dir=data_dir, n_subjects=n_subjects)
    meta = pd.DataFrame(dataset.phenotypic).reset_index(drop=True)
    if len(meta) != len(dataset.rois_cc200):
        raise ValueError(
            f"Metadata length ({len(meta)}) does not match ROI count ({len(dataset.rois_cc200)})."
        )

    matrices: list[np.ndarray] = []
    accepted_rows: list[dict] = []
    rejected_rows: list[dict] = []
    seen_ids: set = set()

    for idx, (ts, row) in enumerate(zip(dataset.rois_cc200, meta.to_dict("records"))):
        reason: str | None = None
        if row.get("DX_GROUP") not in (1, 2):
            reason = "invalid label"
        elif pd.isna(row.get("SUB_ID")) or row["SUB_ID"] in seen_ids:
            reason = "invalid ID"
        else:
            is_valid, ts_reason = validate_roi_timeseries(ts)
            if not is_valid:
                reason = ts_reason

        if reason is not None:
            rejected_rows.append({"index": idx, "reason": reason})
            continue

        try:
            z_matrix = timeseries_to_fisher_z(ts)
        except ValueError as exc:
            rejected_rows.append({"index": idx, "reason": str(exc)})
            continue

        matrices.append(z_matrix)
        accepted_rows.append(row)
        seen_ids.add(row["SUB_ID"])

    if not accepted_rows:
        raise ValueError("No valid participants remained after quality control.")

    participants = pd.DataFrame(accepted_rows)
    X = np.stack(matrices)
    y = (participants["DX_GROUP"].to_numpy() == 1).astype(int)

    participants.to_csv(output_dir / "participants.csv", index=False)
    pd.DataFrame(rejected_rows, columns=["index", "reason"]).to_csv(
        output_dir / "rejected.csv", index=False
    )
    site_counts = pd.crosstab(participants["SITE_ID"], participants["DX_GROUP"])
    site_counts.to_csv(output_dir / "site_counts.csv")

    print(
        f"Downloaded: {len(meta)} | Accepted: {len(participants)} | Rejected: {len(rejected_rows)}"
    )
    print(site_counts)

    if len(participants) < 40 or int(np.bincount(y, minlength=2).min()) < 10:
        raise ValueError("Too few valid participants to construct stratified splits.")

    indices = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.15, stratify=y, random_state=seed
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.15 / 0.85, stratify=y[train_val_idx], random_state=seed
    )

    dataset_path = output_dir / "dataset.npz"
    np.savez_compressed(
        dataset_path, X=X, y=y, train=train_idx, val=val_idx, test=test_idx
    )

    _save_connectivity_preview(X, y, train_idx, output_dir / "connectivity.png")
    print(f"Preparation complete: X={X.shape} -> {dataset_path}")
    return dataset_path


def _save_connectivity_preview(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    output_path: Path,
) -> None:
    """Save a 3-panel Pearson correlation preview (example, ASD mean, control mean)."""
    panels = [
        ("Example (train[0])", np.tanh(X[train_idx[0]])),
        ("ASD train mean", np.tanh(X[train_idx][y[train_idx] == 1]).mean(axis=0)),
        ("Control train mean", np.tanh(X[train_idx][y[train_idx] == 0]).mean(axis=0)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    image = None
    for ax, (title, matrix) in zip(axes, panels):
        mat = matrix.copy()
        np.fill_diagonal(mat, 1.0)
        image = ax.imshow(mat, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_title(title)
    if image is not None:
        fig.colorbar(image, ax=axes.tolist())
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_prepare()
