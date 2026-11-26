# ChurnGuard — Customer Churn Prediction & Retention Support System

ChurnGuard is an end-to-end, CPU-friendly churn-risk decision-support project built around the IBM Telco Customer Churn sample dataset. It compares a majority-class baseline with Logistic Regression, Random Forest, and a tuned XGBoost candidate; calibrates predicted probabilities; selects a recall-weighted operating threshold; explains individual predictions with SHAP; and serves predictions through FastAPI to a Streamlit frontend.

> **Honest project status:** this repository is deployment-ready, but a public deployment is not included in this source bundle. Train the model, add the generated model artifact to your deployment source, and deploy the backend using your own hosting account. Do not describe it as publicly deployed until the live `/health` and `/predict` endpoints have been verified.

## 1. Features

- End-to-end data loading, cleaning, feature engineering, training, evaluation, and serialization.
- Eight engineered features based only on customer attributes available in the input snapshot; none use `Churn`.
- Stratified 80/20 untouched holdout; the development partition is further split into model-training and threshold-validation data.
- Five-fold StratifiedKFold model comparison for Logistic Regression, Random Forest, and tuned XGBoost.
- RandomizedSearchCV over seven XGBoost hyperparameters, with recall as the search objective.
- Majority-class baseline reported alongside the candidate models.
- Recall-weighted model selection: `0.50 × Recall + 0.30 × PR-AUC + 0.20 × F1`.
- Sigmoid probability calibration and an F2-optimized threshold selected on a separate validation partition.
- Holdout classification report, confusion matrix, ROC-AUC, PR-AUC, Brier score, calibration buckets, and segment error analysis.
- Global SHAP summary plot and three local SHAP examples; API returns top-three local drivers.
- Versioned joblib and skops serialization attempts, plus local MLflow experiment tracking.
- FastAPI `POST /predict`, `GET /health`, API-key authentication, JSON request/prediction history, and structured logs.
- Streamlit interface for manual entry and CSV batch scoring. The frontend calls the backend over HTTP; it does not load the model itself.
- Pytest coverage for happy path, missing input, unseen category, authentication failure, and a deterministic API regression contract.
- Docker backend/frontend and a Render Blueprint for backend deployment.

## 2. Dataset

**IBM Telco Customer Churn**: 7,043 rows, 21 original columns, and a binary `Churn` label (`Yes`/`No`). The source repository is [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d); direct CSV: [Telco-Customer-Churn.csv](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv).

The CSV is downloaded automatically on the first training run and SHA-256 checked. Raw data is intentionally excluded from Git. The dataset is a fictional/sample, cross-sectional snapshot; it is not a sequence of monthly snapshots and cannot prove true forward-in-time performance or retention-treatment impact.

## 3. Feature engineering

| Feature | Definition | Why it may help | Leakage check |
|---|---|---|---|
| `tenure_group` | 0–12, 13–24, 25–48, 49–72 months | Captures broad lifecycle stages | Derived only from `tenure` |
| `total_services` | Count of subscribed phone/internet/add-on services | Summarizes service breadth | Uses service columns only |
| `is_new_customer` | 1 when tenure ≤ 6 months | Flags early lifecycle customers | Uses `tenure` only |
| `is_month_to_month` | 1 for month-to-month contracts | Makes flexible contract status explicit | Uses `Contract` only |
| `uses_auto_payment` | 1 for automatic bank transfer/card | Captures payment setup | Uses `PaymentMethod` only |
| `avg_monthly_charge_history` | `TotalCharges / tenure` (0 when tenure is 0) | Approximate historical average billing | Uses observed charges/tenure only; validate availability at decision time |
| `has_internet_service` | 1 when InternetService is not No | Makes internet subscription status explicit | Uses `InternetService` only |
| `monthly_charge_per_service` | MonthlyCharges divided by at least one subscribed service | Normalizes bill level by service breadth | Uses charges/service count only |

`customerID` is excluded. Numeric imputation/scaling and categorical imputation/one-hot encoding are inside a scikit-learn `Pipeline` and are fitted within each CV/training fold. One-hot encoding ignores unseen categories rather than failing.

## 4. Quick start (Windows PowerShell)

Python **3.11** is recommended for the smoothest compatibility across XGBoost, SHAP, scikit-learn, and MLflow.

```powershell
# 1. Open this repository folder in VS Code
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Train, evaluate, explain, and serialize
python -m src.train
```

Optional: increase/decrease randomized search candidates:

```powershell
python -m src.train --n-iter 10
```

The first run downloads the IBM CSV into `data/raw/`. Internet access is needed for this first download. If you already have the exact IBM CSV, place it at `data/raw/Telco-Customer-Churn.csv`.

To measure warm local inference latency after training, run `python scripts/benchmark_inference.py`. It reports median and p95 latency for prediction plus SHAP explanation; cold starts are not included.

## 5. Generated outputs

After successful training, inspect:

- `models/churnguard_latest.joblib` — API inference bundle.
- `models/churnguard_latest.skops` — safe-format artifact if the installed skops version supports every estimator in the selected pipeline; inspect the untrusted-type list before loading.
- `reports/cv_model_comparison.csv` — 5-fold comparison.
- `reports/metrics.json` — holdout metrics and selected threshold.
- `reports/shap_summary.png` — global SHAP plot.
- `reports/local_shap_examples.json` — three local customer examples and top-three drivers.
- `reports/confusion_matrix.png` and `reports/calibration_curve.png`.
- `reports/error_analysis_by_segment.csv` and `reports/holdout_errors.csv`.
- `EVALUATION_REPORT.md` — generated with actual run metrics.
- `mlruns/` — local MLflow tracking data.

No metric values are hard-coded in the documentation. Run training first to populate the evaluation report. Only load joblib artifacts created by a source you trust; `skops` is also saved with an untrusted-type list that must be reviewed before loading.

## 6. Run the API and frontend locally

Create a local secret file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and replace `API_KEY` with a long random value. Then start the backend:

```powershell
uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload
```

Open API docs at `http://127.0.0.1:8000/docs` and health at `http://127.0.0.1:8000/health`.

In a second terminal, activate the same environment and start the frontend:

```powershell
streamlit run frontend/streamlit_app.py
```

The frontend reads `API_URL` and `API_KEY` from environment variables and calls only the HTTP API. It supports single-customer entry and CSV batch scoring.

### Test an API request

PowerShell example (replace the API key with the value in `.env`):

```powershell
$headers = @{ "X-API-Key" = "replace-with-your-key" }
$body = Get-Content .\examples\sample_customer.json -Raw
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -Headers $headers -ContentType "application/json" -Body $body
```

## 7. Run tests

```powershell
pytest -q
```

The API regression test locks the response contract using a deterministic stub predictor. After training, `models/regression_fixture.json` records a known sample/output pair; `tests/test_trained_model_regression.py` checks the saved model against that fixture when the model artifact is present. Update the fixture only as part of a documented model-version change. The preprocessor uses `OneHotEncoder(handle_unknown="ignore")` for unseen categories.

## 8. Docker

Train the model first, then ensure `models/churnguard_latest.joblib` exists. Copy `.env.example` to `.env` and configure `API_KEY`.

```bash
docker compose up --build
```

- API: `http://localhost:8000/docs`
- Streamlit: `http://localhost:8501`

## 9. Deploy the backend (Render Blueprint)

1. Train the model locally.
2. Verify `models/churnguard_latest.joblib` exists and test the API locally.
3. If the artifact is small enough for your Git hosting policy, force-add only this model file (it is ignored by default): `git add -f models/churnguard_latest.joblib`. Otherwise use an approved model-artifact store and update `MODEL_PATH`/Docker build accordingly.
4. Push the repository to GitHub.
5. In Render, create a new Blueprint from the repository and review `render.yaml`.
6. Render generates `API_KEY` as a secret. Copy it into the frontend host's secret settings; never commit it.
7. After deployment, test `https://YOUR-RENDER-SERVICE.onrender.com/health` and a protected `POST /predict` call. Free-tier services may sleep; cold starts are excluded from the typical inference-latency target.

Deploy Streamlit separately (for example, Streamlit Community Cloud) using `frontend/streamlit_app.py`. Set `API_URL` to the public backend URL and `API_KEY` to the backend secret in the frontend platform's secret/environment settings. The frontend and backend must use the same API key.

**Do not paste API keys into source code, screenshots, GitHub issues, or LinkedIn.** The Render service filesystem may be ephemeral; for persistent production prediction history, attach persistent storage or send logs to a managed logging service.

## 10. Monitoring

See [MONITORING_NOTES.md](MONITORING_NOTES.md) for specific features, monitoring cadence, suggested drift thresholds, performance triggers, and retraining guidance.

## 11. Documentation

- [MODEL_CARD.md](MODEL_CARD.md)
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [EVALUATION_REPORT.md](EVALUATION_REPORT.md) (populated by training)
- [MONITORING_NOTES.md](MONITORING_NOTES.md)

## 12. Limitations and responsible use

This is a portfolio/educational decision-support prototype using an IBM fictional telecom sample. It should prioritize cases for human review, not automatically cancel, price, deny, or restrict services. SHAP values are model associations, not causal explanations. The dataset lacks dated monthly snapshots, so a real production deployment needs time-based validation with features captured before the retention decision. A retention intervention must be evaluated separately to establish whether it actually reduces churn.
