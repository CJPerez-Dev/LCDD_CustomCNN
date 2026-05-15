# LCDD_CustomCNN

Custom **2D CNN** (`LungCNN`) for benign vs malignant **LUNA16** lung nodule patch classification, using LIDC malignancy scores merged onto LUNA annotations.

This repository contains **source code and configuration only** — no datasets, trained weights, or result figures. Running the pipeline downloads labels as needed and writes outputs locally.

## What's included

| File | Purpose |
|------|---------|
| `lcd_extended_pipeline.py` | Train 5-fold CV, evaluate held-out test, save metrics/figures locally |
| `01LCDD_Model_Design.ipynb` | Full development notebook (same logic as the pipeline script) |
| `lcd_replot_from_artifacts.py` | Regenerate ROC/loss/metrics plots from `run_artifacts/` (no retrain) |
| `generate_patch_grid.py` | Optional LUNA16 patch montage (no training) |
| `hparams.json` | Hyperparameters (seed, folds, LR, epochs, etc.) |
| `requirements-gpu.txt` / `requirements-cpu.txt` | Pinned Python dependencies |

## Requirements

- Python **3.10+**
- **LUNA16** CT data ([Grand Challenge](https://luna16.grand-challenge.org/) or Kaggle mirror via `kagglehub`)
- **GPU** recommended (~1–3 hours training); CPU supported via `requirements-cpu.txt`
- [Kaggle API credentials](https://www.kaggle.com/settings) if using auto-download

## Setup

```powershell
git clone https://github.com/YOUR_USERNAME/LCDD_CustomCNN.git
cd LCDD_CustomCNN
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-gpu.txt   # or requirements-cpu.txt
```

Verify GPU (optional):

```powershell
python -c "import torch; print('cuda:', torch.cuda.is_available())"
```

### LUNA16 data

Either configure Kaggle and let the code download on first run, or set:

```powershell
$env:LUNA16_ROOT = "C:\path\to\luna16"
```

The root must contain `annotations.csv` and `subset0`–`subset4` folders with `.mhd` / `.raw` volumes.

`lidc_malignancy_mapping.csv` is **auto-downloaded** to the project root on first run if missing.

## Run

**Full train + test + local figures:**

```powershell
python lcd_extended_pipeline.py
```

**Notebook:** open `01LCDD_Model_Design.ipynb` and run cells in order.

### Generated locally (gitignored)

| Path | Contents |
|------|----------|
| `run_artifacts/` | Fold checkpoints (`.pt`), `scores.npz`, metrics JSON/CSV |
| `figures_report/` | ROC, loss curves, metrics table, Grad-CAM PNGs |

Replot without retraining:

```powershell
python lcd_replot_from_artifacts.py
```

## Model summary

- **Architecture:** 3 conv blocks (1→16→32→64) + max pooling → FC-128 (dropout 0.3) → 2 classes
- **Split:** series-level; 15% held-out test; stratified 5-fold CV on development pool
- **Ensemble:** mean malignant probability across 5 fold models on test
- **Threshold τ:** chosen on pooled out-of-fold development scores (balanced accuracy); applied unchanged to test

Example held-out test metrics (seed 42): **AUC-ROC ≈ 0.69**, sensitivity **0.80**, specificity **0.56** at **τ ≈ 0.54**.

## Citation / data

- LUNA16 — https://luna16.grand-challenge.org/
- LIDC-IDRI malignancy mapping — fetched automatically from project Gist on first run

**Research prototype only — not for clinical use.**
