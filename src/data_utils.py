from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.datasets import load_breast_cancer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "breast_cancer.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "breast_cancer_processed.csv"


def ensure_dataset() -> pd.DataFrame:
    """Load breast cancer dataset and persist raw/processed CSVs."""
    if RAW_DATA_PATH.exists():
        df = pd.read_csv(RAW_DATA_PATH)
    else:
        dataset = load_breast_cancer(as_frame=True)
        df = dataset.frame.copy()
        df.to_csv(RAW_DATA_PATH, index=False)

    # Keep processed equal to raw for this project (explicit reproducibility artifact).
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix and target vector."""
    target_col = "target"
    x = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()
    return x, y
