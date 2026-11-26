"""Streamlit UI. All inference is performed by the FastAPI backend over HTTP."""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "")
PREDICT_URL = f"{API_URL}/predict"

st.set_page_config(page_title="ChurnGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ ChurnGuard")
st.caption("Customer churn risk scoring and retention support — decision support for human review.")


def call_api(payload: dict) -> dict:
    response = requests.post(
        PREDICT_URL, json=payload, headers={"X-API-Key": API_KEY}, timeout=20
    )
    response.raise_for_status()
    return response.json()


def to_api_payload(row: pd.Series | dict) -> dict:
    raw = dict(row)
    raw.pop("Churn", None)
    customer_id = raw.pop("customerID", None)
    required = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
    ]
    # The source file has blank TotalCharges for a handful of zero-tenure customers.
    if "TotalCharges" in raw and pd.isna(raw["TotalCharges"]) and int(raw.get("tenure", -1)) == 0:
        raw["TotalCharges"] = 0.0
    missing = [column for column in required if column not in raw or pd.isna(raw[column])]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")
    payload = {key: raw[key] for key in required}
    payload["SeniorCitizen"] = int(payload["SeniorCitizen"])
    payload["tenure"] = int(payload["tenure"])
    payload["MonthlyCharges"] = float(payload["MonthlyCharges"])
    payload["TotalCharges"] = float(payload["TotalCharges"])
    for key in required:
        if key not in {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}:
            payload[key] = str(payload[key])
    if customer_id is not None:
        payload["customerID"] = str(customer_id)
    return payload


with st.sidebar:
    st.subheader("Backend connection")
    st.write(f"API: `{API_URL}`")
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        st.success(f"Backend: {health.get('status')} | Model available: {health.get('model_loaded')}")
    except Exception:
        st.error("Backend is not reachable. Start the FastAPI service first.")

manual_tab, upload_tab = st.tabs(["Single customer", "Upload CSV"])

with manual_tab:
    with st.form("customer_form"):
        st.subheader("Customer profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        with c2:
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox("Multiple lines", ["No phone service", "No", "Yes"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
            backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
            protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        with c3:
            support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            monthly = st.number_input("Monthly charges", min_value=0.0, max_value=1000.0, value=70.0, step=1.0)
            total = st.number_input("Total charges", min_value=0.0, max_value=100000.0, value=float(monthly * tenure), step=5.0)
        submitted = st.form_submit_button("Assess churn risk", type="primary")

    if submitted:
        payload = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
            "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": protection, "TechSupport": support, "StreamingTV": tv,
            "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
        }
        try:
            result = call_api(payload)
            st.subheader("Prediction")
            m1, m2, m3 = st.columns(3)
            m1.metric("Churn probability", f"{result['churn_probability']:.1%}")
            m2.metric("Prediction", result["predicted_label"])
            m3.metric("Risk level", result["risk_level"])
            st.progress(min(max(float(result["churn_probability"]), 0.0), 1.0))
            st.subheader("Why this customer was flagged")
            for driver in result["top_drivers"]:
                st.write(f"- **{driver['feature']}** — {driver['explanation']}")
            st.caption("Model explanations describe learned associations, not causal guarantees. A team member should review the case.")
        except requests.HTTPError as exc:
            st.error(f"API error: {exc.response.text}")
        except Exception as exc:
            st.error(f"Could not score this customer: {exc}")

with upload_tab:
    st.subheader("Batch customer scoring")
    uploaded = st.file_uploader("Upload a CSV containing the Telco customer columns", type=["csv"])
    if uploaded is not None:
        data = pd.read_csv(uploaded)
        st.write(f"Loaded {len(data)} rows.")
        st.dataframe(data.head(5), use_container_width=True)
        limit = st.number_input("Maximum rows to score in this session", min_value=1, max_value=500, value=min(25, len(data)))
        if st.button("Score uploaded customers"):
            outputs = []
            progress = st.progress(0)
            for index, (_, row) in enumerate(data.head(int(limit)).iterrows(), start=1):
                try:
                    result = call_api(to_api_payload(row))
                    outputs.append({
                        "row": index,
                        "churn_probability": result["churn_probability"],
                        "predicted_label": result["predicted_label"],
                        "risk_level": result["risk_level"],
                        "top_drivers": "; ".join(d["feature"] for d in result["top_drivers"]),
                    })
                except Exception as exc:
                    outputs.append({"row": index, "error": str(exc)})
                progress.progress(index / min(int(limit), len(data)))
            results = pd.DataFrame(outputs)
            st.dataframe(results, use_container_width=True)
            st.download_button("Download scored customers", results.to_csv(index=False), "churnguard_predictions.csv", "text/csv")
