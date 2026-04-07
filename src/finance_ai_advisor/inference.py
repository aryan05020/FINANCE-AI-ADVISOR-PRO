from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_PATH
from .features import MODEL_FEATURES, engineer_features
from .recommender import build_tips


def load_bundle(model_path: str | Path = MODEL_PATH):
    return joblib.load(model_path)


def predict_advice(raw_input: dict, model_path: str | Path = MODEL_PATH) -> dict:
    bundle = load_bundle(model_path)
    pipeline = bundle["model"]

    row = pd.DataFrame([raw_input])
    row = engineer_features(row)
    features = row[MODEL_FEATURES]

    prediction = pipeline.predict(features)[0]
    probabilities = pipeline.predict_proba(features)[0] if hasattr(pipeline, "predict_proba") else None
    top_predictions = []
    confidence = None
    if probabilities is not None:
        labels = list(pipeline.classes_)
        order = np.argsort(probabilities)[::-1][:3]
        top_predictions = [
            {"label": labels[idx], "probability": round(float(probabilities[idx]), 4)}
            for idx in order
        ]
        confidence = round(float(np.max(probabilities)), 4)

    row_dict = row.iloc[0].to_dict()
    return {
        "prediction": prediction,
        "confidence": confidence,
        "top_predictions": top_predictions,
        "tips": build_tips(row_dict, prediction),
        "engineered_features": row_dict,
        "model_name": bundle["best_model_name"],
    }
