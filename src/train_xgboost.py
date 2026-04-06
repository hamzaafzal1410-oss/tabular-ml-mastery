from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_utils import PROJECT_ROOT, ensure_dataset, split_features_target

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError(
        "xgboost is required. Install dependencies with: pip install -r requirements.txt"
    ) from exc


RESULTS_PATH = PROJECT_ROOT / "results" / "xgboost_metrics.csv"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "xgboost_pipeline.joblib"


def build_pipeline(columns: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                columns,
            )
        ],
        remainder="drop",
    )
    model = XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def main() -> None:
    df = ensure_dataset()
    x, y = split_features_target(df)
    pipeline = build_pipeline(x.columns.tolist())

    param_dist = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__reg_lambda": [1.0, 2.0, 4.0],
    }

    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_dist,
        n_iter=12,
        scoring="roc_auc",
        n_jobs=-1,
        cv=inner_cv,
        random_state=42,
        verbose=0,
    )
    search.fit(x, y)

    best_model = search.best_estimator_
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": make_scorer(roc_auc_score, response_method="predict_proba"),
    }
    cv_results = cross_validate(best_model, x, y, cv=outer_cv, scoring=scoring, n_jobs=-1)

    metrics = pd.DataFrame(
        {
            "model": ["xgboost_tuned_pipeline"],
            "cv_folds": [5],
            "accuracy_mean": [cv_results["test_accuracy"].mean()],
            "accuracy_std": [cv_results["test_accuracy"].std()],
            "f1_mean": [cv_results["test_f1"].mean()],
            "f1_std": [cv_results["test_f1"].std()],
            "roc_auc_mean": [cv_results["test_roc_auc"].mean()],
            "roc_auc_std": [cv_results["test_roc_auc"].std()],
            "best_params": [str(search.best_params_)],
        }
    )
    metrics.to_csv(RESULTS_PATH, index=False)
    best_model.fit(x, y)
    joblib.dump(best_model, ARTIFACT_PATH)

    print(f"Saved xgboost metrics to: {RESULTS_PATH}")
    print(f"Saved xgboost artifact to: {ARTIFACT_PATH}")
    print(f"Best params: {search.best_params_}")


if __name__ == "__main__":
    main()
