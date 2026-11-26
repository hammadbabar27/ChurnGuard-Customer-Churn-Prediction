"""Train, compare, calibrate, explain, serialize, and track the ChurnGuard model."""
from __future__ import annotations

import argparse
import json
import shutil
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay

from src.data import load_dataset
from src.explainability import create_global_and_local_explanations, get_base_pipeline, to_dense
from src.features import add_engineered_features
from src.modeling import (
    build_candidate_models, calculate_metrics, choose_threshold_for_f2,
    cross_validate_candidates, evaluate_baseline_cv, make_calibrated_model,
    split_data, tune_xgboost,
)
from src.reporting import (
    calibration_table, error_analysis, save_calibration_plot, write_evaluation_report,
)


def log_mlflow(selected_name, best_params, cv_table, final_metrics, threshold, model):
    import mlflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ChurnGuard")
    with mlflow.start_run(run_name=f"{selected_name}-{datetime.now():%Y%m%d-%H%M%S}"):
        mlflow.log_param("selected_model", selected_name)
        mlflow.log_param("decision_threshold", threshold)
        mlflow.log_param("threshold_objective", "F2 on separate validation partition")
        for key, value in best_params.items():
            mlflow.log_param(key, str(value))
        for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]:
            mlflow.log_metric(f"holdout_{key}", float(final_metrics[key]))
        selected_row = cv_table.loc[cv_table.model == selected_name].iloc[0]
        for key in ["accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean", "pr_auc_mean"]:
            mlflow.log_metric(f"cv_{key}", float(selected_row[key]))
        
        mlflow.sklearn.log_model(
            model,
            name="calibrated_model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.calibration._CalibratedClassifier",
                "sklearn.calibration._SigmoidCalibration",
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )



def main():
    parser = argparse.ArgumentParser(description="Train the ChurnGuard churn prediction system")
    parser.add_argument("--data", default="data/raw/Telco-Customer-Churn.csv", help="Path to the IBM Telco CSV")
    parser.add_argument("--n-iter", type=int, default=10, help="RandomizedSearchCV candidates for XGBoost")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    training_date = datetime.now(timezone.utc).strftime("%Y%m%d")
    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    print("[1/8] Loading and validating the IBM Telco Customer Churn dataset...")
    df, quality = load_dataset(args.data)
    print(f"Loaded {len(df):,} customers; churn rate={quality['churn_rate']:.3f}")

    print("[2/8] Creating stratified model, threshold-validation, and untouched holdout partitions...")
    X_model, X_threshold, X_test, y_model, y_threshold, y_test = split_data(df)
    print(f"Model development={len(X_model)}, threshold validation={len(X_threshold)}, holdout={len(X_test)}")

    print("[3/8] Comparing Logistic Regression, Random Forest, and tuned XGBoost with 5-fold stratified CV...")
    candidates = build_candidate_models(y_model)
    xgb_tuned, best_params, search_recall = tune_xgboost(
        candidates["XGBoost (tuned)"], X_model, y_model, n_iter=args.n_iter
    )
    candidates["XGBoost (tuned)"] = xgb_tuned
    cv_table = cross_validate_candidates(candidates, X_model, y_model)
    baseline_cv = evaluate_baseline_cv(X_model, y_model)
    cv_table = pd.concat([pd.DataFrame([baseline_cv]), cv_table], ignore_index=True)
    baseline_score = float(baseline_cv["recall_weighted_score"])
    cv_table["meaningful_improvement_vs_baseline"] = (
        (cv_table["model"] != "Majority-class baseline")
        & (cv_table["recall_mean"] > baseline_cv["recall_mean"])
        & (cv_table["pr_auc_mean"] > baseline_cv["pr_auc_mean"])
        & (cv_table["f1_mean"] > baseline_cv["f1_mean"])
        & (cv_table["recall_weighted_score"] > baseline_score)
    )
    cv_table = cv_table.sort_values("recall_weighted_score", ascending=False).reset_index(drop=True)
    cv_table.to_csv("reports/cv_model_comparison.csv", index=False)
    print(cv_table[["model", "recall_mean", "f1_mean", "roc_auc_mean", "pr_auc_mean", "recall_weighted_score"]].to_string(index=False))

    selected_name = str(cv_table.loc[cv_table.model != "Majority-class baseline"].iloc[0]["model"])
    selected_estimator = candidates[selected_name]
    print(f"Selected by recall-weighted CV objective: {selected_name}")

    print("[4/8] Fitting a sigmoid-calibrated classifier and selecting an F2 threshold on validation data...")
    calibrated_model = make_calibrated_model(selected_estimator)
    calibrated_model.fit(X_model, y_model)
    threshold_probabilities = calibrated_model.predict_proba(X_threshold)[:, 1]
    threshold, threshold_f2 = choose_threshold_for_f2(y_threshold, threshold_probabilities)
    print(f"Selected threshold={threshold:.4f}; validation F2={threshold_f2:.4f}")

    print("[5/8] Evaluating once on the untouched holdout set...")
    holdout_probabilities = calibrated_model.predict_proba(X_test)[:, 1]
    final_metrics = calculate_metrics(y_test, holdout_probabilities, threshold)
    baseline_model = DummyClassifier(strategy="most_frequent").fit(X_model, y_model)
    baseline_probabilities = baseline_model.predict_proba(X_test)[:, 1]
    baseline_metrics = calculate_metrics(y_test, baseline_probabilities, 0.5)
    print("ChurnGuard holdout metrics:", {k: round(final_metrics[k], 4) for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]})
    print("Majority baseline:", {k: round(baseline_metrics[k], 4) for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]})

    print("[6/8] Generating calibration diagnostics, segment error analysis, and SHAP explanations...")
    calibration = calibration_table(y_test, holdout_probabilities)
    calibration.to_csv("reports/calibration_bins.csv", index=False)
    save_calibration_plot(y_test, holdout_probabilities, "reports/calibration_curve.png")
    error_segments = error_analysis(X_test, y_test, holdout_probabilities, threshold, "reports")
    ConfusionMatrixDisplay.from_predictions(
        y_test, (holdout_probabilities >= threshold).astype(int),
        display_labels=["No Churn", "Churn"], cmap="Blues", values_format="d",
    )
    plt.title("ChurnGuard — Untouched Holdout Confusion Matrix")
    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=180)
    plt.close("all")

    base_pipeline = get_base_pipeline(calibrated_model)
    preprocessor = base_pipeline.named_steps["preprocessor"]
    feature_names = list(preprocessor.get_feature_names_out())
    X_reference_transformed = preprocessor.transform(X_model)
    X_holdout_transformed = preprocessor.transform(X_test)
    explainer, local_rows, _ = create_global_and_local_explanations(
        base_pipeline, X_reference_transformed, feature_names,
        X_holdout_transformed, "reports", n_local=3,
    )
    for item in local_rows:
        row_index = item["holdout_row_index"]
        item["predicted_churn_probability"] = float(holdout_probabilities[row_index])
        item["predicted_label"] = "Churn" if holdout_probabilities[row_index] >= threshold else "No Churn"
        item["actual_label"] = "Churn" if int(y_test.iloc[row_index]) == 1 else "No Churn"
    Path("reports/local_shap_examples.json").write_text(json.dumps(local_rows, indent=2), encoding="utf-8")

    print("[7/8] Saving dated joblib/skops artifacts and local MLflow tracking...")
    background_transformed = to_dense(X_reference_transformed[: min(100, X_reference_transformed.shape[0])])
    bundle = {
        "model": calibrated_model,
        "threshold": float(threshold),
        "selected_model_name": selected_name,
        "feature_columns": list(X_model.columns),
        "feature_names": feature_names,
        "background_transformed": background_transformed,
        "training_date": training_date,
        "experiment": "churnguard_telco_recall_weighted",
        "threshold_objective": "F2 on separate validation partition",
    }
    dated_joblib = Path("models") / f"churnguard_{training_date}_recall_weighted_{selected_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.joblib"
    latest_joblib = Path("models/churnguard_latest.joblib")
    joblib.dump(bundle, dated_joblib, compress=3)
    shutil.copy2(dated_joblib, latest_joblib)
    sample_customer = json.loads(Path("examples/sample_customer.json").read_text(encoding="utf-8"))
    sample_engineered = add_engineered_features(pd.DataFrame([sample_customer]))
    sample_probability = float(calibrated_model.predict_proba(sample_engineered)[:, 1][0])
    regression_fixture = {
        "input": sample_customer,
        "expected_probability": sample_probability,
        "expected_label": "Churn" if sample_probability >= threshold else "No Churn",
        "threshold": float(threshold),
        "tolerance": 1e-6,
        "training_date": training_date,
    }
    Path("models/regression_fixture.json").write_text(json.dumps(regression_fixture, indent=2), encoding="utf-8")

    serialization_status = {"joblib": {"status": "success", "path": str(dated_joblib)}}
    try:
        import skops.io as sio
        dated_skops = dated_joblib.with_suffix(".skops")
        sio.dump(bundle, dated_skops)
        untrusted = sio.get_untrusted_types(file=dated_skops)
        serialization_status["skops"] = {
            "status": "success",
            "path": str(dated_skops),
            "untrusted_types_to_review_before_loading": untrusted,
        }
        shutil.copy2(dated_skops, "models/churnguard_latest.skops")
    except Exception as exc:  # keep training usable, but make the serialization limitation visible
        serialization_status["skops"] = {"status": "failed", "reason": repr(exc)}
        print("WARNING: skops serialization did not complete:", repr(exc))

    metrics_payload = {
        "selected_model": selected_name,
        "threshold": threshold,
        "threshold_validation_f2": threshold_f2,
        "best_xgboost_params": best_params,
        "xgboost_random_search_best_recall": search_recall,
        "holdout": final_metrics,
        "majority_baseline_holdout": baseline_metrics,
        "serialization": serialization_status,
    }
    Path("reports/metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    Path("reports/data_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    try:
        log_mlflow(selected_name, best_params, cv_table, final_metrics, threshold, calibrated_model)
        serialization_status["mlflow"] = {"status": "success", "tracking_uri": "file:./mlruns"}
    except Exception as exc:
        serialization_status["mlflow"] = {"status": "failed", "reason": repr(exc)}
        print("WARNING: MLflow logging failed:", repr(exc))
    metrics_payload["serialization"] = serialization_status
    Path("reports/metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("[8/8] Writing EVALUATION_REPORT.md...")
    write_evaluation_report(
        "EVALUATION_REPORT.md", quality, cv_table, selected_name, best_params,
        threshold, threshold_f2, baseline_metrics, final_metrics,
        calibration, error_segments, training_date, serialization_status,
    )
    print("\nTraining complete. Key outputs:")
    print("  - models/churnguard_latest.joblib")
    print("  - reports/shap_summary.png")
    print("  - reports/confusion_matrix.png")
    print("  - reports/calibration_curve.png")
    print("  - reports/local_shap_examples.json")
    print("  - EVALUATION_REPORT.md")
    print("  - mlruns/ (local MLflow experiment history)")


if __name__ == "__main__":
    main()
