
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("ChurnGuard")

with mlflow.start_run(run_name="ChurnGuard-Test"):
    mlflow.log_param("test", "working")
    mlflow.log_metric("accuracy", 0.85)

print("Test run logged successfully!")
