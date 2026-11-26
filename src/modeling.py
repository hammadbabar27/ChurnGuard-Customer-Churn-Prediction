"""Model definitions, CV comparison, tuning, threshold selection, and metrics."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    classification_report, confusion_matrix, f1_score, log_loss,
    precision_score, precision_recall_curve, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import build_preprocessor, add_engineered_features

RANDOM_STATE = 42
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def make_pipeline(classifier) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor()), ("model", classifier)])


def build_candidate_models(y: pd.Series) -> dict[str, Pipeline]:
    positive = max(int((y == 1).sum()), 1)
    negative = max(int((y == 0).sum()), 1)
    scale_pos_weight = negative / positive
    return {
        "Logistic Regression": make_pipeline(
            LogisticRegression(max_iter=2500, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE)
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=250, max_features="sqrt", min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=1,
            )
        ),
        "XGBoost (tuned)": make_pipeline(
            XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE,
                n_jobs=1, verbosity=0,
            )
        ),
    }


def tune_xgboost(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, n_iter: int = 10) -> tuple[Pipeline, dict, float]:
    search_space = {
        "model__n_estimators": [150, 250, 350, 450],
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [0.02, 0.05, 0.08, 0.12],
        "model__subsample": [0.70, 0.85, 1.0],
        "model__colsample_bytree": [0.70, 0.85, 1.0],
        "model__min_child_weight": [1, 3, 5],
        "model__reg_lambda": [1.0, 5.0, 10.0],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=search_space,
        n_iter=n_iter,
        scoring="recall",
        cv=cv,
        refit=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        error_score="raise",
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def cross_validate_candidates(models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, estimator in models.items():
        scores = cross_validate(estimator, X, y, cv=cv, scoring=SCORING, n_jobs=-1, error_score="raise")
        row: dict[str, Any] = {"model": name}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1))
        row["recall_weighted_score"] = (
            0.50 * row["recall_mean"] + 0.30 * row["pr_auc_mean"] + 0.20 * row["f1_mean"]
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("recall_weighted_score", ascending=False).reset_index(drop=True)


def choose_threshold_for_f2(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5, 0.0
    p, r = precision[:-1], recall[:-1]
    f2 = (5 * p * r) / np.maximum(4 * p + r, 1e-12)
    best_index = int(np.nanargmax(f2))
    return float(thresholds[best_index]), float(f2[best_index])


def calculate_metrics(y_true, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "threshold": float(threshold),
        "actual_churn_rate": float(np.mean(y_true)),
        "predicted_churn_rate": float(np.mean(predictions)),
        "false_negative_count": int(confusion_matrix(y_true, predictions, labels=[0, 1])[1, 0]),
        "false_positive_count": int(confusion_matrix(y_true, predictions, labels=[0, 1])[0, 1]),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, predictions, labels=[0, 1], target_names=["No Churn", "Churn"],
            output_dict=True, zero_division=0,
        ),
    }


def make_calibrated_model(estimator: Pipeline) -> CalibratedClassifierCV:
    # Sigmoid calibration is fitted only on the model-training partition using 5-fold CV.
    return CalibratedClassifierCV(estimator=estimator, method="sigmoid", cv=5, ensemble=False)


def split_data(df: pd.DataFrame):
    X_raw = df.drop(columns=["Churn", "customerID"], errors="ignore")
    X = add_engineered_features(X_raw)
    y = df["Churn"].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_model, X_threshold, y_model, y_threshold = train_test_split(
        X_dev, y_dev, test_size=0.20, stratify=y_dev, random_state=RANDOM_STATE + 1
    )
    return X_model, X_threshold, X_test, y_model, y_threshold, y_test


def evaluate_baseline_cv(X: pd.DataFrame, y: pd.Series) -> dict:
    dummy = DummyClassifier(strategy="most_frequent")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(dummy, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
    row = {"model": "Majority-class baseline"}
    for metric in SCORING:
        values = scores[f"test_{metric}"]
        row[f"{metric}_mean"] = float(np.mean(values))
        row[f"{metric}_std"] = float(np.std(values, ddof=1))
    row["recall_weighted_score"] = (
        0.50 * row["recall_mean"] + 0.30 * row["pr_auc_mean"] + 0.20 * row["f1_mean"]
    )
    return row
