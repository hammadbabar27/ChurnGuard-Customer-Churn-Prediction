from fastapi.testclient import TestClient

from app.api import create_app


class StubPredictor:
    """Deterministic predictor for API contract and regression tests."""
    def predict(self, features):
        return {
            "churn_probability": 0.42,
            "predicted_label": "No Churn",
            "risk_level": "Moderate",
            "threshold": 0.50,
            "selected_model": "Test Logistic Regression",
            "top_drivers": [
                {"feature": "Contract Month-to-month", "contribution": 0.18,
                 "direction": "increases", "explanation": "Month-to-month contract increases the model's churn-risk score for this customer."},
                {"feature": "Tenure", "contribution": -0.11,
                 "direction": "reduces", "explanation": "Tenure reduces the model's churn-risk score for this customer."},
                {"feature": "Payment Method", "contribution": 0.07,
                 "direction": "increases", "explanation": "Payment Method increases the model's churn-risk score for this customer."},
            ],
        }


PAYLOAD = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 75.0, "TotalCharges": 900.0,
}


def client(tmp_path):
    app = create_app(predictor=StubPredictor(), api_key="test-secret")
    app.state.history.path = tmp_path / "predictions.jsonl"
    return TestClient(app)


def test_happy_path_prediction(tmp_path):
    response = client(tmp_path).post("/predict", json=PAYLOAD, headers={"X-API-Key": "test-secret"})
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["predicted_label"] in {"Churn", "No Churn"}
    assert len(body["top_drivers"]) == 3


def test_invalid_or_missing_input_returns_422(tmp_path):
    payload = dict(PAYLOAD)
    payload.pop("Contract")
    response = client(tmp_path).post("/predict", json=payload, headers={"X-API-Key": "test-secret"})
    assert response.status_code == 422


def test_unseen_category_is_accepted_by_api(tmp_path):
    payload = dict(PAYLOAD)
    payload["Contract"] = "Experimental contract"
    response = client(tmp_path).post("/predict", json=payload, headers={"X-API-Key": "test-secret"})
    assert response.status_code == 200


def test_authentication_failure_returns_401(tmp_path):
    response = client(tmp_path).post("/predict", json=PAYLOAD, headers={"X-API-Key": "wrong-key"})
    assert response.status_code == 401


def test_known_input_output_regression_contract(tmp_path):
    response = client(tmp_path).post("/predict", json=PAYLOAD, headers={"X-API-Key": "test-secret"})
    body = response.json()
    assert body["churn_probability"] == 0.42
    assert body["predicted_label"] == "No Churn"
    assert body["top_drivers"][0]["feature"] == "Contract Month-to-month"
