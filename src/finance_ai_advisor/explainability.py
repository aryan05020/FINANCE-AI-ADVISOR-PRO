from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import MODEL_PATH, SHAP_IMPORTANCE_PATH
from .features import MODEL_FEATURES, load_and_prepare_dataset
from .inference import load_bundle


def generate_shap_importance(dataset_path: str | Path, output_path: str | Path = SHAP_IMPORTANCE_PATH) -> str:
    try:
        import shap
    except Exception:
        return "shap-not-installed"

    bundle = load_bundle(MODEL_PATH)
    pipeline = bundle["model"]
    estimator = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]

    if not hasattr(estimator, "feature_importances_") and not hasattr(estimator, "coef_"):
        return "explainability-skipped-unsupported-model"

    df = load_and_prepare_dataset(str(dataset_path)).head(50)
    X = df[MODEL_FEATURES]
    X_t = preprocessor.transform(X)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    feature_names = preprocessor.get_feature_names_out()

    try:
        explainer = shap.Explainer(estimator, X_t)
        shap_values = explainer(X_t).values
        if isinstance(shap_values, list):
            values = np.stack(shap_values, axis=-1)
        else:
            values = np.asarray(shap_values)

        if values.ndim == 3:
            scores = np.abs(values).mean(axis=(0, 2))
        elif values.ndim == 2:
            scores = np.abs(values).mean(axis=0)
        else:
            return "shap-generation-failed"

        importance = pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": scores,
        }).sort_values("mean_abs_shap", ascending=False)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        importance.to_csv(output_path, index=False)
        return str(output_path)
    except Exception:
        if hasattr(estimator, "feature_importances_"):
            fallback_scores = estimator.feature_importances_
        elif hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_)
            fallback_scores = np.abs(coef).mean(axis=0) if coef.ndim == 2 else np.abs(coef)
        else:
            fallback_scores = [0.0] * len(feature_names)
        fallback = pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": fallback_scores,
        }).sort_values("mean_abs_shap", ascending=False)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fallback.to_csv(output_path, index=False)
        return "explainability-fallback-model-importance"
