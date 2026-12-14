"""Download ABIDE I preprocessed CC200 ROI time series via Nilearn."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from nilearn.datasets import fetch_abide_pcp

from neuroconnect.config import (
    ABIDE_BAND_PASS_FILTERING,
    ABIDE_DERIVATIVES,
    ABIDE_GLOBAL_SIGNAL_REGRESSION,
    ABIDE_PIPELINE,
    ABIDE_QUALITY_CHECKED,
    DATA_DIR,
    ensure_dirs,
)


def fetch_abide_cc200(
    data_dir: Path = DATA_DIR,
    n_subjects: int | None = None,
):
    """Fetch ABIDE I C-PAC band-pass filtered, no-GSR CC200 ROI time series."""
    ensure_dirs(data_dir)
    return fetch_abide_pcp(
        data_dir=str(data_dir),
        pipeline=ABIDE_PIPELINE,
        band_pass_filtering=ABIDE_BAND_PASS_FILTERING,
        global_signal_regression=ABIDE_GLOBAL_SIGNAL_REGRESSION,
        derivatives=list(ABIDE_DERIVATIVES),
        quality_checked=ABIDE_QUALITY_CHECKED,
        n_subjects=n_subjects,
    )


def run_download(
    data_dir: Path = DATA_DIR,
    n_subjects: int | None = None,
) -> None:
    """Download ABIDE I data and save raw phenotypic metadata to CSV."""
    dataset = fetch_abide_cc200(data_dir=data_dir, n_subjects=n_subjects)
    phenotypic = pd.DataFrame(dataset.phenotypic)
    output_csv = data_dir / "participants.csv"
    phenotypic.to_csv(output_csv, index=False)

    print("ABIDE I download complete.")
    print(f"Participants downloaded: {len(dataset.rois_cc200)}")
    if len(dataset.rois_cc200) > 0:
        print(f"First time-series shape: {dataset.rois_cc200[0].shape}")
    print(f"Phenotypic metadata saved to: {output_csv}")


if __name__ == "__main__":
    run_download()
