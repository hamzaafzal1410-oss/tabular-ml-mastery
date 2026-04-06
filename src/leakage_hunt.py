from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_utils import PROJECT_ROOT, ensure_dataset


LEAKY_RESULTS_PATH = PROJECT_ROOT / "results" / "leaky_metrics.csv"
FIXED_RESULTS_PATH = PROJECT_ROOT / "results" / "fixed_metrics.csv"


def summarize_cv(
    model_name: str,
    cv_results: dict[str, list[float]],
    notes: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": [model_name],
            "cv_folds": [5],
            "accuracy_mean": [float(pd.Series(cv_results["test_accuracy"]).mean())],
            "accuracy_std": [float(pd.Series(cv_results["test_accuracy"]).std())],
            "f1_mean": [float(pd.Series(cv_results["test_f1"]).mean())],
            "f1_std": [float(pd.Series(cv_results["test_f1"]).std())],
            "roc_auc_mean": [float(pd.Series(cv_results["test_roc_auc"]).mean())],
            "roc_auc_std": [float(pd.Series(cv_results["test_roc_auc"]).std())],
            "notes": [notes],
        }
    )


def main() -> None:
    df = ensure_dataset()
    y = df["target"]

    # Intentionally leaky feature: direct copy of the target.
    x_leaky = df.drop(columns=["target"]).copy()
    x_leaky["target_copy_leak"] = y

    leaky_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                x_leaky.columns.tolist(),
            )
        ]
    )
    leaky_pipeline = Pipeline(
        steps=[
            ("preprocessor", leaky_preprocessor),
            ("model", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )

    leaky_cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": make_scorer(roc_auc_score, response_method="predict_proba"),
    }

    leaky_cv_results = cross_validate(
        leaky_pipeline,
        x_leaky,
        y,
        cv=leaky_cv,
        scoring=scoring,
        n_jobs=-1,
    )
    summarize_cv(
        model_name="leaky_logreg_pipeline",
        cv_results=leaky_cv_results,
        notes="Includes target_copy_leak and non-stratified split",
    ).to_csv(LEAKY_RESULTS_PATH, index=False)

    # Fixed setup: remove leaked feature + use stratified CV.
    x_fixed = df.drop(columns=["target"]).copy()
    fixed_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                x_fixed.columns.tolist(),
            )
        ]
    )
    fixed_pipeline = Pipeline(
        steps=[
            ("preprocessor", fixed_preprocessor),
            ("model", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    fixed_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fixed_cv_results = cross_validate(
        fixed_pipeline,
        x_fixed,
        y,
        cv=fixed_cv,
        scoring=scoring,
        n_jobs=-1,
    )
    summarize_cv(
        model_name="fixed_logreg_pipeline",
        cv_results=fixed_cv_results,
        notes="Removed leaked feature and used StratifiedKFold",
    ).to_csv(FIXED_RESULTS_PATH, index=False)

    print(f"Saved leaky metrics to: {LEAKY_RESULTS_PATH}")
    print(f"Saved fixed metrics to: {FIXED_RESULTS_PATH}")


if __name__ == "__main__":
    main()
