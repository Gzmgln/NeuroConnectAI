"""Leave-one-site-out (LOSO) generalization benchmark using SVM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from neuroconnect.config import (
    ANALYSIS_DIR,
    DATASET_PATH,
    PARTICIPANTS_PATH,
    ensure_dirs,
)
from neuroconnect.features import extract_upper_triangle


def run_site_test(
    dataset_path: Path = DATASET_PATH,
    participants_path: Path = PARTICIPANTS_PATH,
    analysis_dir: Path = ANALYSIS_DIR,
    min_class_count: int = 5,
) -> pd.DataFrame:
    """Evaluate an RBF SVM across all eligible ABIDE sites (leave-one-site-out)."""
    ensure_dirs(analysis_dir)
    if not dataset_path.exists() or not participants_path.exists():
        raise FileNotFoundError(
            "Processed dataset or participants metadata missing. Run 'neuroconnect prepare' first."
        )

    data = np.load(dataset_path)
    X, y = data["X"], data["y"]
    meta = pd.read_csv(participants_path)
    if len(meta) != len(y):
        raise ValueError("Participant metadata length does not match dataset labels.")
    if not np.array_equal(y, (meta["DX_GROUP"].to_numpy() == 1).astype(int)):
        raise ValueError("Dataset labels do not align with participants.csv DX_GROUP.")

    features = extract_upper_triangle(X)
    sites = meta["SITE_ID"].to_numpy()
    rows: list[dict] = []

    # Evaluate every eligible site without cherry-picking.
    for site in sorted(set(sites)):
        test_mask = sites == site
        train_mask = ~test_mask
        if int(np.bincount(y[test_mask], minlength=2).min()) < min_class_count:
            continue

        model = make_pipeline(StandardScaler(), SVC())
        model.fit(features[train_mask], y[train_mask])
        scores = model.decision_function(features[test_mask])
        row = {
            "site": site,
            "n": int(test_mask.sum()),
            "auc": float(roc_auc_score(y[test_mask], scores)),
            "accuracy": float(accuracy_score(y[test_mask], model.predict(features[test_mask]))),
        }
        rows.append(row)
        print(row, flush=True)

    result_df = pd.DataFrame(rows)
    output_path = analysis_dir / "site_holdout_svm.csv"
    result_df.to_csv(output_path, index=False)
    print(f"Site holdout evaluation saved to: {output_path}")
    return result_df


if __name__ == "__main__":
    run_site_test()
