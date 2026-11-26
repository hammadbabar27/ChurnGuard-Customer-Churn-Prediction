"""Leakage-conscious feature engineering for the IBM Telco Churn snapshot."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

ENGINEERED_FEATURES = [
    "tenure_group", "total_services", "is_new_customer",
    "is_month_to_month", "uses_auto_payment", "avg_monthly_charge_history",
    "has_internet_service", "monthly_charge_per_service",
]

FEATURE_COLUMNS = BASE_FEATURES + ENGINEERED_FEATURES
NUMERIC_FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "total_services", "is_new_customer", "is_month_to_month",
    "uses_auto_payment", "has_internet_service", "avg_monthly_charge_history",
    "monthly_charge_per_service",
]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "tenure_group",
]


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add only features computable from the customer snapshot (never from Churn)."""
    df = frame.copy()
    for column in BASE_FEATURES:
        if column not in df.columns:
            raise ValueError(f"Missing required input feature: {column}")

    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # The source has blank TotalCharges for a few zero-tenure customers.
    df["TotalCharges"] = total.mask((df["tenure"].fillna(-1) == 0) & total.isna(), 0)

    tenure = df["tenure"].fillna(0)
    df["tenure_group"] = pd.cut(
        tenure,
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 months", "13-24 months", "25-48 months", "49-72 months"],
        include_lowest=True,
    ).astype("object")

    yes_no_service_columns = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    service_flags = pd.DataFrame(index=df.index)
    for column in yes_no_service_columns:
        service_flags[column] = df[column].astype(str).str.strip().str.lower().eq("yes").astype(int)
    # InternetService is a service category, not a Yes/No field.
    service_flags["InternetService"] = df["InternetService"].astype(str).str.strip().str.lower().ne("no").astype(int)
    df["total_services"] = service_flags.sum(axis=1).astype(float)
    df["is_new_customer"] = (tenure <= 6).astype(int)
    df["is_month_to_month"] = df["Contract"].astype(str).eq("Month-to-month").astype(int)
    df["uses_auto_payment"] = df["PaymentMethod"].astype(str).isin(
        ["Bank transfer (automatic)", "Credit card (automatic)"]
    ).astype(int)
    safe_tenure = tenure.replace(0, np.nan)
    historical_average = df["TotalCharges"] / safe_tenure
    df["avg_monthly_charge_history"] = historical_average.replace([np.inf, -np.inf], np.nan).fillna(0).round(2)
    df["has_internet_service"] = df["InternetService"].astype(str).str.strip().ne("No").astype(int)
    df["monthly_charge_per_service"] = df["MonthlyCharges"] / df["total_services"].clip(lower=1)
    return df[FEATURE_COLUMNS].copy()


def build_preprocessor() -> ColumnTransformer:
    """All learned preprocessing is fitted inside each CV/training fold."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
