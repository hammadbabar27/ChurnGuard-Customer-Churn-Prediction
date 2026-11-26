"""Load the trained artifact and return calibrated risk plus local SHAP drivers."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import shap

from src.explainability import build_explainer, get_base_pipeline, make_driver_list, normalize_values, to_dense
from src.features import add_engineered_features


class ChurnPredictor:
    def __init__(self, model_path: str):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.threshold = float(bundle["threshold"])
        self.selected_model_name = bundle["selected_model_name"]
        self.feature_names = list(bundle["feature_names"])
        self.base_pipeline = get_base_pipeline(self.model)
        self.background = np.asarray(bundle["background_transformed"], dtype=float)
        self.explainer = build_explainer(self.base_pipeline, self.background, self.feature_names)

    def predict(self, customer_features: dict) -> dict:
        raw_frame = pd.DataFrame([customer_features])
        frame = add_engineered_features(raw_frame)
        probabilities = self.model.predict_proba(frame)[:, 1]
        probability = float(probabilities[0])
        predicted = int(probability >= self.threshold)

        transformed = to_dense(self.base_pipeline.named_steps["preprocessor"].transform(frame))
        explanation = self.explainer(transformed)
        values = normalize_values(explanation)[0]
        drivers = make_driver_list(self.feature_names, values, transformed[0], top_n=3)
        high_risk_cutoff = min(1.0, max(0.65, self.threshold + 0.15))
        if probability >= high_risk_cutoff:
            risk_level = "High"
        elif probability >= self.threshold:
            risk_level = "Moderate"
        else:
            risk_level = "Low"
        return {
            "churn_probability": probability,
            "predicted_label": "Churn" if predicted else "No Churn",
            "risk_level": risk_level,
            "threshold": self.threshold,
            "selected_model": self.selected_model_name,
            "top_drivers": drivers,
        }
