from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CLASSIFICATION_REPORT_PATH,
    FEATURE_IMPORTANCE_PATH,
    LEADERBOARD_PATH,
    METRICS_PATH,
    MODEL_PATH,
    REPORTS_DIR,
)
from .features import CATEGORICAL_FEATURES, GROUP_COL, MODEL_FEATURES, NUMERIC_FEATURES, TARGET_COL, load_and_prepare_dataset


def _pipelines() -> dict[str, Pipeline]:
    tree_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    linear_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    return {
        "logistic_regression": Pipeline([
            ("preprocessor", linear_preprocessor),
            ("model", LogisticRegression(max_iter=4000, class_weight="balanced", random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("preprocessor", tree_preprocessor),
            ("model", RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42)),
        ]),
        "extra_trees": Pipeline([
            ("preprocessor", tree_preprocessor),
            ("model", ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=42)),
        ]),
    }


def train_and_save(dataset_path: str | Path) -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_prepare_dataset(str(dataset_path))
    X = df[MODEL_FEATURES].copy()
    y = df[TARGET_COL].copy()
    groups = df[GROUP_COL].copy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    groups_test = groups.iloc[test_idx]

    leaderboard: list[dict] = []
    cv = GroupKFold(n_splits=5)
    pipelines = _pipelines()

    for model_name, pipeline in pipelines.items():
        scores: list[float] = []
        for tr_idx, val_idx in cv.split(X_train, y_train, groups=groups_train):
            model = clone(pipeline)
            model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            preds = model.predict(X_train.iloc[val_idx])
            scores.append(float(f1_score(y_train.iloc[val_idx], preds, average="macro", zero_division=0)))
        leaderboard.append({
            "model": model_name,
            "cv_macro_f1_mean": round(float(np.mean(scores)), 4),
            "cv_macro_f1_std": round(float(np.std(scores)), 4),
        })

    leaderboard.sort(key=lambda x: x["cv_macro_f1_mean"], reverse=True)
    best_model_name = leaderboard[0]["model"]
    final_model = pipelines[best_model_name]
    final_model.fit(X_train, y_train)
    test_preds = final_model.predict(X_test)

    metrics = {
        "best_model": best_model_name,
        "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "test_macro_f1": round(float(f1_score(y_test, test_preds, average="macro", zero_division=0)), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "unique_users_train": int(groups_train.nunique()),
        "unique_users_test": int(groups_test.nunique()),
        "target_classes": int(y.nunique()),
    }

    bundle = {
        "model": final_model,
        "best_model_name": best_model_name,
        "leaderboard": leaderboard,
        "model_features": MODEL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "target_labels": sorted(y.unique().tolist()),
    }

    joblib.dump(bundle, MODEL_PATH)
    pd.DataFrame(leaderboard).to_csv(LEADERBOARD_PATH, index=False)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    CLASSIFICATION_REPORT_PATH.write_text(
        json.dumps(classification_report(y_test, test_preds, zero_division=0, output_dict=True), indent=2),
        encoding="utf-8",
    )

    estimator = final_model.named_steps["model"]
    feature_names = final_model.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(estimator, "feature_importances_"):
        scores = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_)
        scores = np.abs(coef).mean(axis=0) if coef.ndim == 2 else np.abs(coef)
    else:
        scores = np.zeros(len(feature_names))

    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": scores,
    }).sort_values("importance", ascending=False)
    feature_importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    return metrics
