# ChurnGuard Model Card

## Model overview

- **Name:** ChurnGuard
- **Task:** Binary classification — estimate the probability that a customer is labelled as churned in the IBM Telco sample.
- **Model candidates:** Logistic Regression, Random Forest, XGBoost.
- **Selected model:** Populated by `src.train` in `EVALUATION_REPORT.md` and `reports/metrics.json`.
- **Output:** Calibrated churn probability, threshold-based label, risk band, and top-three local SHAP drivers.
- **Training artifact:** Versioned joblib and skops serialization attempt; local MLflow run.

## Intended use

- Educational demonstration of an end-to-end churn workflow.
- Prioritize a human retention team's review queue.
- Explore model evaluation, probability calibration, local/global interpretation, API serving, and monitoring.

## Out-of-scope / non-use

- Do not automatically terminate, restrict, or deny service.
- Do not use as the sole basis for pricing, credit, eligibility, or other consequential decisions.
- Do not infer causal reasons for churn from SHAP values.
- Do not assume that contacting a flagged customer will prevent churn; intervention effectiveness requires a separate experiment.
- Do not use the model as a production early-warning system without time-based validation on real, appropriately governed operational data.

## Data

The project uses IBM's public Telco Customer Churn sample (7,043 rows, 21 source columns). It is a fictional/sample cross-sectional snapshot. `customerID` is excluded. `Churn` is the binary target. The raw CSV is fetched from IBM's public GitHub repository and checksum-verified; it is not committed to this repository.

## Features

The system uses 19 original customer/account/service attributes plus eight engineered attributes: tenure group, service count, new-customer flag, month-to-month flag, automatic-payment flag, internet-service flag, historical average monthly charge, and monthly charge per subscribed service. All engineered features are computed from input fields, not from `Churn`.

## Evaluation protocol

- Stratified 20% final holdout, untouched until final evaluation.
- Remaining development data split into a model-training partition and a separate threshold-validation partition.
- Five-fold stratified CV for model comparison and XGBoost tuning.
- XGBoost randomized search optimizes recall; final candidate selection uses a recall-weighted score (50% recall, 30% PR-AUC, 20% F1).
- Sigmoid calibration is fitted using 5-fold CV on model-training data.
- Operating threshold is selected by maximizing F2 on the separate threshold-validation partition.
- The majority-class baseline is reported alongside candidates.

## Metrics

Run `python -m src.train` to populate `EVALUATION_REPORT.md` and `reports/metrics.json` with actual CV and holdout metrics. No performance number is claimed in this template because the model has not been trained in this artifact-generation environment.

## Explainability

Global SHAP summary is saved to `reports/shap_summary.png`. Three local holdout examples are written to `reports/local_shap_examples.json`. API responses include the top three local SHAP drivers translated into plain English. Explanations describe associations learned by the model; they are not causal.

## Known limitations

1. The source data is a cross-sectional sample, not time-indexed monthly customer history.
2. The source label indicates churn in the observed sample period; there is no explicit prediction horizon for a future retention action.
3. Some fields, such as total charges and tenure, may reflect information accumulated close to the observed outcome. Production use requires confirming that each field is available at the intended prediction timestamp.
4. The sample may not represent current customers, products, prices, payment behavior, or geography.
5. Calibration and threshold performance can change under population drift.
6. False positives consume retention-team capacity; false negatives miss customers who may churn. Thresholds must be set with business capacity and intervention cost in mind.
7. A high predicted probability does not imply that a customer will churn or that a particular intervention will change the outcome.

## Ethical and operational considerations

Use minimal data, restrict access to prediction logs, set retention periods, and provide human review. Avoid using sensitive or proxy variables without a documented legal and fairness review. Evaluate segment-level error rates and monitor for uneven impact before any real deployment.

## Maintenance

Re-train only with an approved, representative, time-stamped dataset; re-run the full evaluation; compare against the prior model and majority baseline; review calibration and segment errors; and version the artifact and model card together.
