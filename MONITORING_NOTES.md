# ChurnGuard Monitoring Notes

These notes describe a practical monitoring plan for a portfolio prototype. They are not an automated production monitoring service.

## 1. Prediction history

The API appends one JSON object per successful prediction to `logs/predictions.jsonl`, including timestamp, request ID, input feature values, predicted probability, label, risk level, threshold, selected model, and top SHAP drivers. `customerID` is not stored. Restrict access to this file and define a retention period before using real customer data. On ephemeral hosting, local files may disappear after restart; use persistent storage or managed logging for production.

## 2. Feature distributions to monitor

| Feature | What to monitor | Why it matters |
|---|---|---|
| `tenure` / `tenure_group` | Median, quantiles, share of new customers, bucket proportions | Customer lifecycle mix can shift |
| `Contract` | Month-to-month / one-year / two-year proportions | Contract mix is a strong churn-related signal |
| `PaymentMethod` | Category proportions, especially electronic check and automatic payment | Billing behavior can change |
| `InternetService` | DSL / fiber / no-internet proportions | Product mix changes affect model inputs |
| `MonthlyCharges` | Mean, median, quantiles, upper tail | Pricing and plan changes shift the input distribution |
| `TotalCharges` | Missing/zero rate, quantiles, relationship with tenure | Billing data quality and tenure mix can drift |
| `total_services` | Mean and distribution of service counts | Bundling and product adoption can change |
| `is_month_to_month` | Rate of month-to-month contracts | Important account mix indicator |
| `uses_auto_payment` | Automatic-payment adoption rate | Payment channel adoption can shift |
| `monthly_charge_per_service` | Mean, spread, outlier rate | May flag billing or feature-pipeline changes |
| Prediction outputs | Churn probability distribution, high-risk share, predicted positive rate | Detects score distribution changes |

## 3. Cadence

- **Daily:** API availability, request volume, error rate, latency, missing/invalid input rate, prediction-log write failures.
- **Weekly:** feature distributions, category frequencies, missingness, probability distribution, high-risk share, and PSI/JS drift statistics against the training reference.
- **Monthly (once labels mature):** precision, recall, F1, PR-AUC, ROC-AUC, Brier score, calibration buckets, and false-negative/false-positive rates by Contract and tenure group.
- **After every data/schema/model change:** run the full test suite and a shadow evaluation before promoting a new artifact.

## 4. Suggested alert thresholds

These are initial operational heuristics, not universal statistical laws; tune them with observed volumes and business owners.

- Population Stability Index (PSI) above **0.20**: investigate; above **0.30**: consider material drift and pause automatic prioritization until reviewed.
- Feature missingness increases by **5 percentage points** or exceeds **5%**: investigate upstream data quality.
- Churn prevalence shifts by **5 percentage points** from the reference population: investigate label/population changes.
- Holdout-like recall drops below the agreed business floor (initial discussion point: **0.60**) or PR-AUC drops by **15% relative** to the approved benchmark: review the model and threshold.
- Brier score worsens by **20% relative** or calibration buckets show persistent gaps greater than **10 percentage points**: recalibrate and reassess threshold.
- API 5xx rate above **1%** over a meaningful traffic window, or typical warm inference latency above **2 seconds**: investigate service health.

Do not trigger retraining solely because one feature's PSI crosses a threshold. Confirm the data pipeline, sample size, and business context first.

## 5. Retraining trigger and process

Consider retraining when at least one of these is true:

1. Labelled recent data shows recall/PR-AUC or calibration has breached the agreed performance floor for two consecutive review windows.
2. A sustained, material feature or churn-rate shift is confirmed and is not a data-quality bug.
3. Product, pricing, contract, or payment policy changes alter customer behavior or feature semantics.
4. The approved training dataset has been refreshed with a sufficiently large and representative new time period.

Retraining checklist:

1. Freeze a timestamped training snapshot and document feature availability at the intended prediction time.
2. Run schema/data-quality checks and inspect duplicates, missingness, and target definition.
3. Use a time-based validation split where dated customer snapshots are available; do not rely only on random splits for production claims.
4. Re-run baseline, model comparison, tuning, calibration, threshold selection, segment error analysis, and SHAP.
5. Compare with the current deployed model on the same recent holdout; require documented improvement and no unacceptable segment regression.
6. Version the artifacts, model card, evaluation report, and training data reference together.
7. Deploy gradually, monitor, and keep a rollback artifact.

## 6. Known monitoring limitation

The IBM sample is a cross-sectional snapshot and does not provide monthly feature histories or a future observation window. It supports a portfolio demonstration of drift-monitoring design, but it cannot demonstrate real temporal drift or a validated production retraining trigger. A production system needs dated snapshots and mature churn labels.
