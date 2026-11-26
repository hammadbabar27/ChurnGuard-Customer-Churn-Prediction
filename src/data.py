"""Dataset download, validation, and leakage-safe target preparation."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import requests

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
EXPECTED_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
REQUIRED_COLUMNS = {
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(destination: str | Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    destination.write_bytes(response.content)
    actual = sha256_file(destination)
    if actual != EXPECTED_SHA256:
        destination.unlink(missing_ok=True)
        raise ValueError(
            "Dataset checksum did not match the expected IBM sample. "
            "Do not train on an unverified or modified file."
        )
    return destination


def load_dataset(path: str | Path = "data/raw/Telco-Customer-Churn.csv") -> tuple[pd.DataFrame, dict]:
    path = Path(path)
    if not path.exists():
        print(f"Dataset not found at {path}; downloading the public IBM sample...")
        download_dataset(path)

    actual_hash = sha256_file(path)
    if actual_hash != EXPECTED_SHA256:
        raise ValueError(
            f"Dataset checksum mismatch for {path}. Expected {EXPECTED_SHA256}, got {actual_hash}. "
            "If you intentionally use another equivalent dataset, update the source documentation and checksum."
        )

    df = pd.read_csv(path)
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    quality = {
        "rows_before_deduplication": int(len(df)),
        "duplicate_customer_ids": int(df["customerID"].duplicated().sum()),
        "duplicate_full_rows": int(df.duplicated().sum()),
        "raw_totalcharges_blank": int(df["TotalCharges"].astype(str).str.strip().eq("").sum()),
        "source_sha256": actual_hash,
    }
    # This is one customer per row in the IBM snapshot. Keep the first row for duplicate IDs.
    df = df.drop_duplicates(subset=["customerID"], keep="first").copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[(pd.to_numeric(df["tenure"], errors="coerce") == 0) & df["TotalCharges"].isna(), "TotalCharges"] = 0.0
    df["Churn"] = df["Churn"].astype(str).str.strip().map({"No": 0, "Yes": 1})
    if df["Churn"].isna().any():
        raise ValueError("Target Churn contains values other than Yes/No.")
    quality["rows_after_deduplication"] = int(len(df))
    quality["churn_rate"] = float(df["Churn"].mean())
    return df, quality
