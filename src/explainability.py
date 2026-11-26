"""SHAP global and local explanations with plain-English driver summaries."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse
from sklearn.linear_model import LogisticRegression


def to_dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def get_base_pipeline(calibrated_model):
    fitted = getattr(calibrated_model, "calibrated_classifiers_", None)
    if not fitted:
        raise RuntimeError("Calibrated model has no fitted base estimators.")
    calibrated_classifier = fitted[0]
    estimator = getattr(calibrated_classifier, "estimator", None)
    if estimator is None:
        estimator = getattr(calibrated_classifier, "base_estimator", None)
    if estimator is None:
        raise RuntimeError("Could not retrieve the fitted base estimator for SHAP.")
    return estimator


def build_explainer(base_pipeline, background_transformed: np.ndarray, feature_names: list[str]):
    model = base_pipeline.named_steps["model"]
    background = np.asarray(background_transformed, dtype=float)
    # Interventional SHAP avoids unstable correlation-dependent allocations for
    # highly correlated engineered billing variables in the linear candidate.
    if isinstance(model, LogisticRegression):
        return shap.LinearExplainer(model, shap.maskers.Independent(background))
    if hasattr(model, "feature_importances_") or hasattr(model, "get_booster"):
        return shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
    return shap.Explainer(model, background, feature_names=feature_names)


def normalize_values(explanation) -> np.ndarray:
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        # Binary classifiers commonly return [rows, features, classes].
        if values.shape[-1] >= 2:
            values = values[:, :, 1]
        elif values.shape[1] >= 2:
            values = values[:, 1, :]
    if values.ndim == 1:
        values = values.reshape(1, -1)
    return values


def display_feature_name(raw_name: str) -> str:
    name = re.sub(r"^(num|cat)__", "", str(raw_name))
    special = {
        "total_services": "Total subscribed services",
        "is_new_customer": "New-customer flag",
        "is_month_to_month": "Month-to-month contract flag",
        "uses_auto_payment": "Automatic-payment flag",
        "has_internet_service": "Internet-service flag",
        "avg_monthly_charge_history": "Average historical monthly charge",
        "monthly_charge_per_service": "Monthly charge per service",
        "SeniorCitizen": "Senior-citizen indicator",
        "MonthlyCharges": "Monthly charges",
        "TotalCharges": "Total charges",
        "tenure": "Customer tenure",
    }
    if name in special:
        return special[name]
    for prefix, label in [("Contract_", "Contract"), ("tenure_group_", "Tenure group"),
                          ("PaymentMethod_", "Payment method"), ("InternetService_", "Internet service"),
                          ("MultipleLines_", "Multiple lines"), ("OnlineSecurity_", "Online security"),
                          ("OnlineBackup_", "Online backup"), ("DeviceProtection_", "Device protection"),
                          ("TechSupport_", "Tech support"), ("StreamingTV_", "Streaming TV"),
                          ("StreamingMovies_", "Streaming movies"), ("PhoneService_", "Phone service"),
                          ("PaperlessBilling_", "Paperless billing"), ("Partner_", "Partner"),
                          ("Dependents_", "Dependents"), ("gender_", "Gender")]:
        if name.startswith(prefix):
            return f"{label}: {name[len(prefix):]}"
    return name.replace("_", " ").strip().capitalize()


def make_driver_list(feature_names, shap_values, row_values, top_n: int = 3) -> list[dict]:
    values = np.asarray(shap_values).reshape(-1)
    order = np.argsort(np.abs(values))[::-1][:top_n]
    drivers = []
    for index in order:
        contribution = float(values[index])
        direction = "increases" if contribution > 0 else "reduces"
        feature = display_feature_name(feature_names[index])
        drivers.append({
            "feature": feature,
            "contribution": contribution,
            "direction": direction,
            "explanation": f"The customer's observed {feature.lower()} pushes the model toward {'higher' if contribution > 0 else 'lower'} churn risk.",
        })
    return drivers


def create_global_and_local_explanations(
    base_pipeline,
    X_reference_transformed,
    feature_names,
    X_holdout_transformed,
    output_dir: str | Path,
    n_local: int = 3,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    background = to_dense(X_reference_transformed[: min(100, X_reference_transformed.shape[0])])
    explainer = build_explainer(base_pipeline, background, list(feature_names))
    sample = to_dense(X_holdout_transformed[: min(500, X_holdout_transformed.shape[0])])
    explanation = explainer(sample)
    values = normalize_values(explanation)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(values, sample, feature_names=list(feature_names), show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close("all")

    local_rows = []
    for row_index in range(min(n_local, len(sample))):
        local_rows.append({
            "holdout_row_index": row_index,
            "top_drivers": make_driver_list(feature_names, values[row_index], sample[row_index], top_n=3),
        })
    return explainer, local_rows, values
