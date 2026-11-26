# ChurnGuard — 3–5 Minute Demo Script

Use real outputs from your own training run. Do not show synthetic smoke-test metrics as project results.

## 0:00–0:30 — Problem and goal

“ChurnGuard is a customer churn prediction and retention-support prototype. Instead of showing only an accuracy score, it produces a calibrated churn probability, a risk label, and an explanation that can help a retention team prioritize human review.”

## 0:30–1:15 — Data and leakage-safe pipeline

- Show the IBM Telco dataset source and data schema in `README.md`.
- Briefly explain that `customerID` is excluded and eight engineered features use only customer input fields, not the `Churn` target.
- Show the preprocessing pipeline: imputation, scaling, and one-hot encoding are fitted inside CV folds.
- Mention the stratified development/threshold/holdout split and the untouched 20% final holdout.

## 1:15–2:00 — Model comparison and evaluation

- Open `EVALUATION_REPORT.md` and `reports/cv_model_comparison.csv`.
- Show the majority-class baseline next to Logistic Regression, Random Forest, and tuned XGBoost.
- Explain the recall-weighted selection score: 50% recall, 30% PR-AUC, 20% F1.
- Show the selected operating threshold, confusion matrix, PR-AUC, ROC-AUC, classification report, and Brier/calibration check.

## 2:00–2:45 — Explainability and error analysis

- Show `reports/shap_summary.png` for global drivers.
- Open `reports/local_shap_examples.json` and explain one customer's top-three drivers in plain English.
- Show `reports/error_analysis_by_segment.csv`; identify one segment with a higher false-negative rate and explain why the retention team should review that weakness.

## 2:45–3:45 — Live API and frontend

- Open `http://localhost:8000/docs` and show `GET /health` and authenticated `POST /predict`.
- Submit `examples/sample_customer.json` with the API key configured locally (never show the key on screen).
- Open Streamlit and enter the same customer; show probability, label, risk band, and top-three explanations.
- Mention that Streamlit calls FastAPI over HTTP and does not load the model directly.

## 3:45–4:30 — Monitoring and deployment

- Show `MONITORING_NOTES.md` and the JSONL prediction history design.
- Show Docker files and `render.yaml`.
- If you have completed public deployment, show the real public `/health` URL and one authenticated prediction. If not, say the deployment configuration is prepared and deployment is the remaining account-specific step.

## 4:30–5:00 — Limitations and conclusion

“IBM's dataset is a cross-sectional sample and does not contain dated monthly snapshots. It is suitable for a reproducible learning prototype, but production early-warning claims require time-based data and validation. SHAP explains model associations, not causation. The tool supports human prioritization rather than automatic customer decisions.”
