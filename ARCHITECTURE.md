# ChurnGuard Architecture

## High-level flow

```mermaid
flowchart TD
    A[IBM Telco CSV] --> B[Data validation and cleaning]
    B --> C[Leakage-safe feature engineering]
    C --> D[Stratified model / threshold / holdout split]
    D --> E[5-fold CV and RandomizedSearchCV]
    E --> F[Recall-weighted model selection]
    F --> G[Sigmoid calibration]
    G --> H[F2 threshold selection on validation partition]
    H --> I[Untouched holdout evaluation]
    I --> J[SHAP global and local explanations]
    I --> K[Joblib + skops + MLflow artifacts]
    K --> L[FastAPI POST /predict]
    L --> M[Structured prediction history]
    L --> N[Streamlit frontend over HTTP]
```

## Training boundary

- `src/data.py` downloads and checksum-verifies the IBM sample, validates the schema, removes duplicate customer IDs, and converts `TotalCharges` to numeric.
- `src/features.py` derives eight customer-only features and creates a `ColumnTransformer`.
- `src/modeling.py` creates the majority baseline and three candidates, uses 5-fold stratified CV, tunes XGBoost with RandomizedSearchCV, chooses a model using a recall-weighted score, calibrates probabilities, and selects an F2 threshold on a separate validation partition.
- The final stratified 20% holdout is evaluated once after all model and threshold choices are fixed.
- `src/explainability.py` generates global SHAP and local driver explanations.
- `src/train.py` writes reports, model artifacts, and local MLflow tracking.

## Serving boundary

- `app/api.py` validates inputs, requires `X-API-Key`, loads the joblib bundle, returns probability/label/risk level/top-three SHAP drivers, and writes JSONL prediction history.
- `frontend/streamlit_app.py` calls `/health` and `/predict` over HTTP only. It does not import training code or load model files.
- The API uses `models/churnguard_latest.joblib`; the dated artifact remains available for experiment traceability.

## API contract

### `GET /health`

Returns service status and whether a model artifact is available.

### `POST /predict`

- Header: `X-API-Key: <secret>`
- Body: customer features from the sample JSON in `examples/sample_customer.json`.
- Response: `churn_probability`, `predicted_label`, `risk_level`, `threshold`, `selected_model`, `top_drivers`, and `request_id`.
- Invalid/missing typed fields return HTTP 422. Invalid/missing API key returns HTTP 401.

FastAPI provides interactive API documentation at `/docs`.

## Security and logging

- API key is read from an environment variable; no secret is stored in source control.
- Customer ID is excluded from the model and prediction history.
- Prediction input/output history is appended to `logs/predictions.jsonl`.
- The local JSONL file is suitable for a portfolio demonstration only. A production service should use access-controlled persistent storage, define retention, and avoid logging unnecessary customer attributes.

## Deployment topology

The FastAPI backend is containerized with `Dockerfile` and has a Render Blueprint in `render.yaml`. The Streamlit frontend is independently containerized with `Dockerfile.frontend` and can be run locally or hosted separately. Set `API_URL` and `API_KEY` in the frontend hosting environment. Public deployment is complete only after the live health endpoint and authenticated prediction endpoint are verified.
