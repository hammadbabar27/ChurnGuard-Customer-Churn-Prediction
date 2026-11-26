"""Evaluation tables, calibration diagnostics, error analysis, and report writer."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve


def calibration_table(y_true, probabilities, n_bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"actual": np.asarray(y_true), "probability": np.asarray(probabilities)})
    # Quantile bins keep counts reasonably balanced when probability mass is concentrated.
    frame["probability_bucket"] = pd.qcut(
        frame["probability"], q=min(n_bins, frame["probability"].nunique()),
        duplicates="drop", labels=False,
    )
    return frame.groupby("probability_bucket", observed=True).agg(
        customers=("actual", "size"),
        mean_predicted_probability=("probability", "mean"),
        observed_churn_rate=("actual", "mean"),
    ).reset_index()


def save_calibration_plot(y_true, probabilities, path: str | Path) -> None:
    observed, predicted = calibration_curve(y_true, probabilities, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    ax.plot(predicted, observed, marker="o", label="ChurnGuard")
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Probability calibration on untouched holdout")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def error_analysis(X_test: pd.DataFrame, y_true, probabilities, threshold: float, output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    frame = X_test.copy().reset_index(drop=True)
    frame["actual"] = np.asarray(y_true)
    frame["predicted"] = predictions
    frame["error_type"] = np.select(
        [(frame.actual == 1) & (frame.predicted == 0), (frame.actual == 0) & (frame.predicted == 1)],
        ["False Negative", "False Positive"], default="Correct",
    )
    outputs = []
    for segment_column in ["Contract", "tenure_group"]:
        summary = frame.groupby(segment_column, dropna=False).apply(
            lambda group: pd.Series({
                "customers": len(group),
                "actual_churners": int((group.actual == 1).sum()),
                "false_negatives": int(((group.actual == 1) & (group.predicted == 0)).sum()),
                "false_positives": int(((group.actual == 0) & (group.predicted == 1)).sum()),
                "false_negative_rate": float(
                    ((group.actual == 1) & (group.predicted == 0)).sum() / max((group.actual == 1).sum(), 1)
                ),
                "false_positive_rate": float(
                    ((group.actual == 0) & (group.predicted == 1)).sum() / max((group.actual == 0).sum(), 1)
                ),
            }), include_groups=False,
        ).reset_index().rename(columns={segment_column: "segment"})
        summary.insert(0, "segment_type", segment_column)
        outputs.append(summary)
    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(output_dir / "error_analysis_by_segment.csv", index=False)
    frame.loc[frame.error_type != "Correct"].to_csv(output_dir / "holdout_errors.csv", index=False)
    return result


def write_evaluation_report(
    path: str | Path,
    data_quality: dict,
    cv_table: pd.DataFrame,
    selected_name: str,
    best_params: dict,
    threshold: float,
    threshold_f2: float,
    baseline_metrics: dict,
    final_metrics: dict,
    calibration: pd.DataFrame,
    error_segments: pd.DataFrame,
    training_date: str,
    serialization_status: dict,
):
    path = Path(path)
    def pct(value): return f"{value:.3f}"
    matrix = final_metrics["confusion_matrix"]
    class_report = final_metrics["classification_report"]
    top_error = error_segments.sort_values("false_negative_rate", ascending=False).head(3)
    cv_columns = ["model", "accuracy_mean", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean", "pr_auc_mean", "recall_weighted_score"]
    if "meaningful_improvement_vs_baseline" in cv_table.columns:
        cv_columns.append("meaningful_improvement_vs_baseline")
    cv_md = cv_table[cv_columns].to_markdown(index=False, floatfmt=".3f")
    calibration_md = calibration.to_markdown(index=False, floatfmt=".3f")
    error_md = top_error.to_markdown(index=False, floatfmt=".3f")
    eligible_weaknesses = error_segments[
        (error_segments["customers"] >= 10) & (error_segments["actual_churners"] >= 5)
    ].sort_values("false_negative_rate", ascending=False)
    if len(eligible_weaknesses):
        weakness = eligible_weaknesses.iloc[0]
        weakness_text = (
            f"The highest false-negative rate among segments with at least 10 customers and 5 actual churners "
            f"is {weakness['segment_type']} = {weakness['segment']} "
            f"({weakness['false_negatives']:.0f} missed churners out of {weakness['actual_churners']:.0f} actual churners; "
            f"FN rate {weakness['false_negative_rate']:.1%}). Treat this as a segment to investigate, not proof of causation."
        )
    else:
        weakness_text = "No segment met the minimum sample-size rule (10 customers and 5 actual churners); inspect the full table before claiming a systematic weakness."
    selected_cv_row = cv_table.loc[cv_table.model == selected_name].iloc[0]
    selected_beats_baseline = bool(selected_cv_row.get("meaningful_improvement_vs_baseline", False))
    holdout_beats_baseline = bool(final_metrics["recall"] > baseline_metrics["recall"] and final_metrics["pr_auc"] > baseline_metrics["pr_auc"] and final_metrics["f1"] > baseline_metrics["f1"])
    path.write_text(f"""# ChurnGuard — Evaluation Report

**Training date:** {training_date}  
**Dataset:** IBM Telco Customer Churn sample  
**Holdout:** untouched, stratified 20% test partition  
**Threshold:** {threshold:.4f} (selected on a separate validation partition by maximizing F2)  
**Selected model:** {selected_name}  
**CV meaningful improvement over majority baseline:** {'Yes' if selected_beats_baseline else 'No'}  
**Untouched-holdout improvement over majority baseline (recall, PR-AUC, F1):** {'Yes' if holdout_beats_baseline else 'No'}

> This report is generated by `python -m src.train`. The holdout metrics below are calculated once after model selection and threshold selection. Do not manually edit metric values.

## 1. Data quality and split

```json
{json.dumps(data_quality, indent=2)}
```

The original customer identifier is excluded from model features. Duplicate customer IDs are removed before splitting. `TotalCharges` is parsed as numeric; blank values for zero-tenure records are set to zero. Feature engineering uses customer attributes only and does not use the target label.

## 2. Cross-validated model comparison

Five-fold stratified CV on the model-development partition. Selection score = `0.50 × Recall + 0.30 × PR-AUC + 0.20 × F1`, reflecting the business priority of finding churners while retaining useful precision.

{cv_md}

**Selected model:** {selected_name}. The final column explicitly marks whether each candidate improves recall, PR-AUC, F1, and the recall-weighted score over the majority baseline. The holdout comparison above separately checks whether the selected model improves recall, PR-AUC, and F1 on unseen data. Review predicted-positive volume against the retention team's contact capacity.

## 3. Hyperparameter search

RandomizedSearchCV used 5-fold StratifiedKFold and recall as the tuning objective. Best configuration:

```json
{json.dumps(best_params, indent=2, default=str)}
```

## 4. Untouched holdout performance

| Metric | Majority baseline | ChurnGuard |
|---|---:|---:|
| Accuracy | {baseline_metrics['accuracy']:.3f} | {final_metrics['accuracy']:.3f} |
| Precision | {baseline_metrics['precision']:.3f} | {final_metrics['precision']:.3f} |
| Recall | {baseline_metrics['recall']:.3f} | {final_metrics['recall']:.3f} |
| F1 | {baseline_metrics['f1']:.3f} | {final_metrics['f1']:.3f} |
| ROC-AUC | {baseline_metrics['roc_auc']:.3f} | {final_metrics['roc_auc']:.3f} |
| PR-AUC | {baseline_metrics['pr_auc']:.3f} | {final_metrics['pr_auc']:.3f} |
| Brier score (lower is better) | {baseline_metrics['brier_score']:.3f} | {final_metrics['brier_score']:.3f} |

Actual holdout churn rate: {final_metrics['actual_churn_rate']:.3f}; predicted-positive rate: {final_metrics['predicted_churn_rate']:.3f}; false negatives: {final_metrics['false_negative_count']}; false positives: {final_metrics['false_positive_count']}. Review predicted-positive volume against the retention team's available contact capacity.

Confusion matrix (rows = actual [No Churn, Churn], columns = predicted [No Churn, Churn]):

```text
{matrix}
```

Classification report:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No Churn | {class_report['No Churn']['precision']:.3f} | {class_report['No Churn']['recall']:.3f} | {class_report['No Churn']['f1-score']:.3f} | {int(class_report['No Churn']['support'])} |
| Churn | {class_report['Churn']['precision']:.3f} | {class_report['Churn']['recall']:.3f} | {class_report['Churn']['f1-score']:.3f} | {int(class_report['Churn']['support'])} |
| Macro avg | {class_report['macro avg']['precision']:.3f} | {class_report['macro avg']['recall']:.3f} | {class_report['macro avg']['f1-score']:.3f} | {int(class_report['macro avg']['support'])} |
| Weighted avg | {class_report['weighted avg']['precision']:.3f} | {class_report['weighted avg']['recall']:.3f} | {class_report['weighted avg']['f1-score']:.3f} | {int(class_report['weighted avg']['support'])} |

The majority baseline predicts every customer as non-churn. Its accuracy can look respectable because churn is the minority class, but its churn recall is zero. ChurnGuard should be judged primarily on its ability to surface likely churners and the number of false positives the retention team can handle.

## 5. Calibration check

Brier score: **{final_metrics['brier_score']:.4f}** (lower is better). The table compares average predicted probabilities with observed churn rates by probability bucket. Large gaps indicate probabilities need further calibration or more representative data.

{calibration_md}

See `reports/calibration_curve.png` for the reliability plot.

## 6. Error analysis

The segment table below highlights where false negatives are concentrated. A false negative is an actual churner the system did not flag; these are especially important for a recall-prioritized retention workflow.

{error_md}

See `reports/error_analysis_by_segment.csv` and `reports/holdout_errors.csv` for full detail. Treat small segment counts cautiously.

**Systematic weakness to investigate:** {weakness_text}

## 7. Global and local interpretation

- `reports/shap_summary.png` provides the global SHAP summary plot.
- `reports/local_shap_examples.json` contains three holdout customer examples with top-three drivers and plain-English explanations.
- The API returns the top-three local SHAP drivers for each request.

SHAP describes model associations, not causal reasons. It does not prove that changing a feature will prevent churn.

## 8. Artifact and experiment tracking

```json
{json.dumps(serialization_status, indent=2, default=str)}
```

The training run is logged locally in `mlruns/` using MLflow. Versioned artifacts are stored in `models/`.

## 9. Limitations and deployment interpretation

This IBM dataset is a cross-sectional sample snapshot, not a sequence of dated customer snapshots. It cannot establish a true forward-looking prediction horizon or prove that retention actions cause customers to stay. Before production use, validate on time-based data with features frozen at the outreach decision date, calibrate on recent representative data, and monitor drift. Use this system to prioritize human review, not to automatically deny service, change prices, or make consequential decisions.
""", encoding="utf-8")
