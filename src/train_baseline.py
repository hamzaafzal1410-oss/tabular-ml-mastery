from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from data_utils import PROJECT_ROOT, ensure_dataset, split_features_target


RESULTS_PATH = PROJECT_ROOT / "results" / "baseline_metrics.csv"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "baseline_pipeline.joblib"


def add_safe_features(x: pd.DataFrame) -> pd.DataFrame:
    """
    Add deterministic row-level features only from X.
    This is leakage-safe because target is never used.
    """
    x_copy = x.copy()
    x_copy["radius_area_ratio"] = x_copy["mean radius"] / (x_copy["mean area"] + 1e-6)
    x_copy["texture_smooth_interaction"] = x_copy["mean texture"] * x_copy["mean smoothness"]
    return x_copy


def build_pipeline(x_columns: list[str]) -> Pipeline:
    numeric_features = x_columns
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_pipeline, numeric_features)],
        remainder="drop",
    )

    model = DecisionTreeClassifier(max_depth=3, random_state=42)

    pipeline = Pipeline(
        steps=[
            ("safe_feature_engineering", FunctionTransformer(add_safe_features, validate=False)),
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    return pipeline


def main() -> None:
    df = ensure_dataset()
    x, y = split_features_target(df)

    pipeline = build_pipeline(x.columns.tolist())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": make_scorer(roc_auc_score, response_method="predict_proba"),
    }

    cv_results = cross_validate(pipeline, x, y, cv=cv, scoring=scoring, n_jobs=-1)
    metrics = pd.DataFrame(
        {
            "model": ["baseline_tree_pipeline"],
            "cv_folds": [5],
            "accuracy_mean": [cv_results["test_accuracy"].mean()],
            "accuracy_std": [cv_results["test_accuracy"].std()],
            "f1_mean": [cv_results["test_f1"].mean()],
            "f1_std": [cv_results["test_f1"].std()],
            "roc_auc_mean": [cv_results["test_roc_auc"].mean()],
            "roc_auc_std": [cv_results["test_roc_auc"].std()],
        }
    )
    metrics.to_csv(RESULTS_PATH, index=False)

    # Fit final model on full data to persist reproducible artifact.
    pipeline.fit(x, y)
    joblib.dump(pipeline, ARTIFACT_PATH)
    print(f"Saved baseline metrics to: {RESULTS_PATH}")
    print(f"Saved baseline artifact to: {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
