# AHSS: Activity-Conditioned Historical Source Selection

Official implementation for **"Choosing Between Own-Series and Peer History for Retail Sales Forecasting under Rare Activity Combinations"**.

## Overview

**AHSS** is a three-stage seven-day retail sales forecasting framework that dynamically selects between own-series history and peer-group history for each forecast week without retraining the base forecaster:

1. **Within-Source Retrieval & Activity-Matched Reweighting (`src/ahss/candidates.py`, `src/ahss/balance.py`)**: Retrieves completed historical weeks separately from own-series and peer banks, then solves a simplex-constrained quadratic program to reconstruct the planned multi-factor activity profile.
2. **Forward-Residual Source Selection with Calendar-Week Shrinkage (`src/ahss/learning.py`, `src/ahss/local.py`)**: Estimates the expected error gap between own-series and peer references using a chronological global linear model paired with a calendar-week-shrunk low-rank kernel local residual correction.
3. **Two-Stage Instance-Level Gating (`src/ahss/fusion.py`)**: Fuses the selected activity reference with a sales-shape reference and a frozen base forecast.

## Repository Structure

```text
AHSS-Code/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── ahss/                     # Core AHSS library
│   └── retail_data/              # Retail dataset loaders and split configurations
├── scripts/                      # Data download and preprocessing scripts
└── experiments/                  # Benchmark, ablation, sensitivity, and cross-backbone runners
```

## Installation

Python 3.10+ is recommended. Install the core dependencies via:

```bash
pip install -r requirements.txt
```

Optional baseline and cross-backbone experiments require their corresponding model libraries (e.g., `xgboost`, `lightgbm`, `torch`, `transformers`, and `tirex-2`). All experiments in the paper were run on a Linux server equipped with eight NVIDIA RTX A6000 GPUs.

## Data Preparation

The experiments use four publicly available retail benchmarks (**Favorita**, **M5**, **Rossmann**, and **Rohlik**). Place or download the raw public datasets and run the preprocessing script under `scripts/` to generate the chronological Fit / Dev. / Test panels:

```bash
bash scripts/prepare.sh
```

## Running Experiments

All evaluation scripts are located under `experiments/` and accept dataset names (`favorita`, `m5`, `rossmann`, `rohlik`) along with panel and output directories:

- **Main method, ablations, and sensitivity sweeps**: run `experiments/run.py` on the prepared panels.
- **Conventional and external baselines**: run `experiments/baselines.py` and `experiments/recent_baselines.py`.
- **Cross-backbone evaluation**: run `experiments/run_supplement.sh` across the tested backbones (`lightgbm`, `tirex2`, `patchtst`, `sparsetsf`).
- **Metric aggregation**: summarize WAPE and MAE across completed runs using `experiments/audit_metrics.py`.

## License

This codebase is released under the MIT License (see `LICENSE`).
