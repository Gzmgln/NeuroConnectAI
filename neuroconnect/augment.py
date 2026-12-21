"""Time-series crop augmentation: several connectivity matrices per subject.

Each subject's ROI time series is cut into ``n_crops`` random contiguous windows and a
Fisher-z upper-triangle feature vector is computed for every window. During training
the crops of *training subjects only* are added as extra samples (same label); validation
and test subjects are always represented by their full-length features.

Run once after ``prepare`` (re-reads the cached ABIDE files, no new download needed):
``neuroconnect augment``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuroconnect.config import (
    AUG_CROPS,
    AUG_MIN_FRACTION,
    AUG_MIN_TIMEPOINTS,
    AUGMENTED_PATH,
    DATA_DIR,
    DATASET_PATH,
    PARTICIPANTS_PATH,
    RANDOM_SEED,
)
from neuroconnect.features import extract_upper_triangle, timeseries_to_fisher_z


def random_crop_features(
    timeseries: np.ndarray,
    n_crops: int,
    rng: np.random.Generator,
    min_fraction: float = AUG_MIN_FRACTION,
    min_timepoints: int = AUG_MIN_TIMEPOINTS,
) -> np.ndarray:
    """Return ``(n_crops, n_edges)`` Fisher-z edge vectors from random contiguous windows."""
    ts = np.asarray(timeseries, dtype=float)
    n_t = ts.shape[0]
    win = int(min(n_t, max(min_timepoints, round(min_fraction * n_t))))
    feats = []
    for _ in range(n_crops):
        z = None
        for _attempt in range(5):
            start = int(rng.integers(0, n_t - win + 1))
            try:
                z = timeseries_to_fisher_z(ts[start : start + win])
                break
            except ValueError:  # constant ROI inside the window -> try another window
                z = None
        if z is None:
            z = timeseries_to_fisher_z(ts)
        feats.append(extract_upper_triangle(z))
    return np.stack(feats).astype(np.float32)


def run_augment(
    data_dir=DATA_DIR,
    dataset_path=DATASET_PATH,
    participants_path=PARTICIPANTS_PATH,
    output_path=AUGMENTED_PATH,
    n_crops: int = AUG_CROPS,
    seed: int = RANDOM_SEED,
):
    """Build ``augmented.npz`` aligned row-by-row with ``dataset.npz``."""
    from neuroconnect.download import fetch_abide_cc200

    if not participants_path.exists() or not dataset_path.exists():
        raise FileNotFoundError("Run 'neuroconnect prepare' first.")

    participants = pd.read_csv(participants_path)
    n_expected = len(np.load(dataset_path)["y"])
    if len(participants) != n_expected:
        raise ValueError("participants.csv and dataset.npz are out of sync; rerun 'prepare'.")

    dataset = fetch_abide_cc200(data_dir=data_dir)
    meta = pd.DataFrame(dataset.phenotypic).reset_index(drop=True)
    id_to_idx = {sid: i for i, sid in enumerate(meta["SUB_ID"])}

    rng = np.random.default_rng(seed)
    n_edges = 200 * 199 // 2
    A = np.empty((len(participants), n_crops, n_edges), dtype=np.float16)
    for row, sid in enumerate(participants["SUB_ID"]):
        ts = dataset.rois_cc200[id_to_idx[sid]]
        A[row] = random_crop_features(ts, n_crops, rng)

    np.savez_compressed(output_path, A=A, sub_id=participants["SUB_ID"].to_numpy())
    print(f"Augmentation complete: A={A.shape} -> {output_path}")
    return output_path
