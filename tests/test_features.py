import pandas as pd

from src.features import add_engineered_features, build_preprocessor


BASE_ROW = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 75.0, "TotalCharges": 900.0,
}


def test_feature_engineering_does_not_require_or_use_target():
    frame = pd.DataFrame([BASE_ROW, {**BASE_ROW, "tenure": 36, "Contract": "Two year"}])
    result = add_engineered_features(frame)
    assert "Churn" not in result.columns
    assert {"tenure_group", "total_services", "is_new_customer", "is_month_to_month", "uses_auto_payment"}.issubset(result.columns)


def test_preprocessor_accepts_unseen_category():
    train = pd.DataFrame([
        BASE_ROW,
        {**BASE_ROW, "Contract": "One year", "PaymentMethod": "Mailed check", "InternetService": "DSL"},
        {**BASE_ROW, "Contract": "Two year", "PaymentMethod": "Credit card (automatic)", "InternetService": "No"},
    ])
    test = pd.DataFrame([{**BASE_ROW, "Contract": "Experimental contract"}])
    preprocessor = build_preprocessor()
    preprocessor.fit(add_engineered_features(train))
    transformed = preprocessor.transform(add_engineered_features(test))
    assert transformed.shape[0] == 1
