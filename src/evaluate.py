from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    baseline_path = RESULTS_DIR / "baseline_metrics.csv"
    leaky_path = RESULTS_DIR / "leaky_metrics.csv"
    fixed_path = RESULTS_DIR / "fixed_metrics.csv"
    xgb_path = RESULTS_DIR / "xgboost_metrics.csv"

    frames = []
    for path in [baseline_path, leaky_path, fixed_path, xgb_path]:
        if path.exists():
            frames.append(pd.read_csv(path))

    if not frames:
        raise FileNotFoundError("No metrics files found in results/. Run training scripts first.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(by="roc_auc_mean", ascending=False)
    output_path = RESULTS_DIR / "model_comparison.csv"
    combined.to_csv(output_path, index=False)
    print(combined.to_string(index=False))
    print(f"\nSaved combined model comparison to: {output_path}")


if __name__ == "__main__":
    main()
