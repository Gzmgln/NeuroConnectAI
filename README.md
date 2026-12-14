# NeuroConnectAI

**NeuroConnectAI** is a reproducible resting-state fMRI functional connectivity classification and explainability research pipeline built on the **ABIDE I** (Autism Brain Imaging Data Exchange) dataset using **C-PAC** preprocessed **CC200** ROI time series.

> **Course Project:** Bu proje **BSM-440 Yapay Sinir Ağları** dersi kapsamında yapılmıştır.
>
> **Disclaimer:** Research use only. Outputs are uncalibrated research scores and non-causal attributions — **not** a clinical diagnostic tool.

---

## Overview

NeuroConnectAI evaluates classical and deep learning models for distinguishing Autism Spectrum Disorder (ASD) from Typically Developing Controls (TDC) using functional connectivity matrices derived from 200-region Craddock parcellation (`rois_cc200`):

- **Preprocessing & QC:** Downloads quality-checked ABIDE I (`cpac`, band-pass filtered, no global signal regression) time series via `nilearn`, filters invalid labels/IDs/signals, computes symmetric Fisher-z connectivity matrices ($200 \times 200$, yielding $19{,}900$ unique upper-triangle edges), and creates stratified 70 / 15 / 15 train / validation / test splits (856 accepted participants across 20 sites; 15 rejected).
- **Model Benchmarks:** Compares `Dummy`, RBF `SVM`, `MLP`, `MLP_no_dropout` (ablation), `PCA_MLP` (128 PCA components), and a 2D `CNN` directly on the connectivity matrix.
- **Statistical Evaluation:** Computes bootstrap 95% ROC-AUC confidence intervals, one-sided Mann-Whitney U $p$-values ($H_1: \text{AUC} > 0.5$), ROC curves, confusion matrices, and training loss curves.
- **Cross-Site Generalization:** Runs a Leave-One-Site-Out (LOSO) SVM benchmark across all 18 eligible ABIDE acquisition sites (no cherry-picking).
- **Explainability & Dashboard:** Generates training-set group connectivity differences, validation-set MLP `gradient × input` edge attributions, a circular connectogram, optional 3D interactive brain HTML, and a Streamlit research dashboard.

---

## Benchmark Results (ABIDE I, C-PAC CC200)

Pre-computed test-set metrics (`analysis/analysis.csv`, $N = 856$ accepted subjects):

| Model | ROC-AUC | 95% CI | Macro-F1 | Accuracy | Sensitivity | Specificity | $p$ ($\text{AUC} > 0.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP** | **0.753** | [0.666, 0.834] | **0.705** | **0.705** | **0.717** | 0.696 | $3.97 \times 10^{-7}$ |
| **SVM** | 0.710 | [0.616, 0.799] | 0.669 | 0.674 | 0.583 | 0.754 | $2.06 \times 10^{-5}$ |
| **PCA_MLP** | 0.693 | [0.601, 0.782] | 0.661 | 0.667 | 0.583 | 0.739 | $8.30 \times 10^{-5}$ |
| **MLP_no_dropout** | 0.648 | [0.550, 0.740] | 0.581 | 0.597 | 0.433 | 0.739 | $1.97 \times 10^{-3}$ |
| **CNN** | 0.523 | [0.420, 0.623] | 0.348 | 0.535 | 0.000 | 1.000 | $0.324$ |
| **Dummy** | 0.500 | [0.500, 0.500] | 0.348 | 0.535 | 0.000 | 1.000 | $1.000$ |

Leave-One-Site-Out SVM generalization across 18 eligible sites (`analysis/site_holdout_svm.csv`): mean AUC **0.719** (range `0.487` at OHSU to `0.859` at LEUVEN_2; `0.810` at NYU, $n = 170$).

---

## Requirements & Installation

This project is pinned to **Python 3.11.9** and the verified scientific stack (`tensorflow==2.21.0`, `scikit-learn==1.9.1`, `nilearn==0.14.1`, `numpy==2.4.6`, `pandas==3.1.1`, `scipy==1.17.1`, `matplotlib==3.11.2`, `joblib==1.6.0`, `streamlit==1.67.0`).

### Option 1: Using `uv` (Recommended)

`uv` automatically installs Python 3.11.9 (per `.python-version`) and syncs the exact locked environment from `uv.lock`:

```bash
uv sync
```

Run commands directly with `uv run`:

```bash
uv run streamlit run app.py
uv run neuroconnect --help
```

### Option 2: Using `pip` and `requirements.txt`

Make sure **Python 3.11** (recommended `3.11.9`) is active:

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Run commands via `python -m neuroconnect` or `streamlit`:

```bash
streamlit run app.py
python -m neuroconnect --help
```

---

## Usage

### Launch the Research Dashboard

Pre-computed figures and tables under `analysis/` and `visualizations/` are included in the repository, so you can inspect the dashboard immediately after installing dependencies:

```bash
# With uv
uv run streamlit run app.py

# With activated venv
streamlit run app.py
```

### Run the Pipeline End-to-End

All pipeline stages are exposed through the unified CLI (`uv run neuroconnect <stage>` or `python -m neuroconnect <stage>`):

```bash
# 1. Download ABIDE I C-PAC CC200 data (optional; `prepare` also fetches automatically)
uv run neuroconnect download

# 2. Quality control, Fisher-z matrices, and stratified 70/15/15 split -> data/processed/
uv run neuroconnect prepare

# 3. Train Dummy, SVM, MLP, MLP_no_dropout, PCA_MLP, and CNN -> data/results/ & saved_models/
uv run neuroconnect train

# 4. Statistical evaluation (bootstrap CIs, p-values, ROC, confusion & loss plots) -> analysis/
uv run neuroconnect evaluate

# 5. Leave-one-site-out SVM generalization benchmark -> analysis/site_holdout_svm.csv
uv run neuroconnect site-test

# 6. Group difference map, MLP attribution, and connectogram -> visualizations/
uv run neuroconnect visualize

# Or run stages 2–6 sequentially:
uv run neuroconnect run-all
```

> **Optional 3D Anatomical Connectome:** If you place independently verified CC200 MNI coordinates (columns: `roi,x,y,z` with `roi` ordered `1..200`) at `data/cc200_coordinates.csv`, `neuroconnect visualize` will also export an interactive 3D connectome to `visualizations/brain.html`.

### Run Unit Tests

```bash
uv run python -m unittest discover -s tests -v
```

---

## Project Structure

```text
NeuroConnectAI/
├── pyproject.toml           # Project metadata, pinned dependencies, and CLI entry point
├── uv.lock                  # Reproducible lockfile for uv
├── requirements.txt         # Pinned dependencies for pip install -r requirements.txt
├── .python-version          # Pinned Python 3.11.9 interpreter version
├── app.py                   # Streamlit research dashboard
├── neuroconnect/
│   ├── __init__.py
│   ├── __main__.py          # Allows `python -m neuroconnect`
│   ├── cli.py               # Unified CLI across all pipeline stages
│   ├── config.py            # Shared paths and constants
│   ├── features.py          # ROI QC validation & Fisher-z upper-triangle extraction
│   ├── download.py          # ABIDE I C-PAC CC200 fetcher (Nilearn)
│   ├── prepare.py           # QC filtering, Fisher-z transform, stratified splits
│   ├── train.py             # Classical & Keras model training
│   ├── evaluate.py          # Bootstrap AUC CIs, Mann-Whitney U p-values, ROC/CM/loss plots
│   ├── site_test.py         # Leave-one-site-out SVM generalization benchmark
│   └── visualize.py         # Group difference, gradient × input attribution, connectogram
├── tests/
│   └── test_features.py     # Unit tests for feature extraction and CLI
├── analysis/                # Pre-computed benchmark tables, ROC, confusion & loss plots
└── visualizations/          # Pre-computed group difference, attribution & connectogram figures
```

---

## Acknowledgments

- Data source: [ABIDE Preprocessed (Preprocessed Connectomes Project)](http://preprocessed-connectomes-project.github.io/abide/), fetched via [Nilearn](https://nilearn.github.io/).
- Original repository: [yarendeniztezcan/NeuroConnectAI](https://github.com/yarendeniztezcan/NeuroConnectAI).
