# Tabular ML Mastery: Baseline, Leakage Hunt, and Fix

This project builds a reproducible classification pipeline on the sklearn Breast Cancer dataset, demonstrates intentional data leakage, and fixes it correctly.

## Project Structure

- `data/raw` and `data/processed`: persisted dataset snapshots
- `notebooks/01_eda.ipynb`: EDA starter notebook
- `src/train_baseline.py`: sklearn pipeline + 5-fold CV baseline
- `src/leakage_hunt.py`: intentionally leaky experiment + corrected experiment
- `src/train_xgboost.py`: tuned XGBoost pipeline (simple randomized search)
- `src/evaluate.py`: combines all metrics into `results/model_comparison.csv`
- `artifacts/`: saved trained pipelines
- `results/`: saved experiment metrics

## Leakage Source (Intentional)

- Added `target_copy_leak` feature that is a direct copy of the label.
- Used non-stratified random `KFold` in leaky setup.
- Leakage symptom: near-perfect metrics in `results/leaky_metrics.csv` ("too good to be true").

## Proper Fix Applied

- Removed leaked feature entirely in fixed setup.
- Switched to `StratifiedKFold` for robust classification CV.
- Kept preprocessing inside sklearn `Pipeline` / `ColumnTransformer` only.

## Reproducible Run

1. Install dependencies:
   - `pip install -r requirements.txt`
2. Run everything end-to-end:
   - `python run_all.py`

Outputs produced:

- `results/baseline_metrics.csv`
- `results/leaky_metrics.csv`
- `results/fixed_metrics.csv`
- `results/xgboost_metrics.csv`
- `results/model_comparison.csv`
- `artifacts/baseline_pipeline.joblib`
- `artifacts/xgboost_pipeline.joblib`

## Results Snapshot

Current run metrics:

- Leaky (`results/leaky_metrics.csv`): accuracy `0.9982`, F1 `0.9986`, ROC-AUC `1.0000`
- Fixed (`results/fixed_metrics.csv`): accuracy `0.9737`, F1 `0.9794`, ROC-AUC `0.9953`
- Baseline (`results/baseline_metrics.csv`): accuracy `0.9245`, F1 `0.9400`, ROC-AUC `0.9342`
- Tuned XGBoost (`results/xgboost_metrics.csv`): accuracy `0.9666`, F1 `0.9736`, ROC-AUC `0.9946`

Interpretation:

- Leaky scores are artificially inflated because the model sees target information.
- Fixed scores are realistic after leakage removal and proper CV.
- Tuned XGBoost beats the baseline clearly across all key metrics.
