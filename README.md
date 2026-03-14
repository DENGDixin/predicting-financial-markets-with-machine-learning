# Predicting Financial Markets with Machine Learning

This repository contains my course project for intraday cryptocurrency cross-sectional prediction and portfolio construction.

## Current status

### `v1`

`v1` is the current reproducible baseline version.

- Validation Sharpe: `21.84`
- Main notebook: `Notebooks/project_v1.ipynb`
- Active targets in this version: `raw_1h` and `demean_1h`
- Active model used for the reported result: `Ridge(alpha=200.0)`

In this version, I first preprocess the external `feature_*.csv` files with the script in `scripts/generate_engineered_feature_parquets.py`, then load the generated parquet features inside the notebook.

### `exp`

`exp` refers to ongoing experiments that are not the main baseline yet.

These experiments currently include:

- changing the portfolio / position construction rule;
- changing the feature preprocessing method.

## Reproducing `v1`

To reproduce my `v1` pipeline, you only need the course data from the instructor.

### 1. Put the provided data into `data/`

The repository expects the teacher-provided files to be placed under:

```text
data/in_sample/
```

This includes the main market file and the external feature files used by the preprocessing script.

### 2. Run the preprocessing script

This script converts the external `feature_*.csv` files into parquet feature blocks:

```powershell
python scripts/generate_engineered_feature_parquets.py
```

It creates preprocessed files such as:

- `data/in_sample/preprocessed/engineered_features_all_zscore.parquet`
- `data/in_sample/preprocessed/engineered_features_all_rank.parquet`

### 3. Run the `v1` notebook

Open and run:

```text
Notebooks/project_v1.ipynb
```

The notebook loads the preprocessed external features, builds the notebook-side features, trains the baseline model in walk-forward mode, and evaluates the strategy.

## Notes

- The external engineered features are preprocessed before notebook training.
- The `v1` notebook is the reference version for the reported Sharpe above.
- `project_exp.ipynb` is for research in progress rather than the frozen baseline.
