"""MLflow tracking for local and Databricks training runs."""

from importlib.metadata import version

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature


def configure_tracking(profile):
    if profile:
        mlflow.set_tracking_uri(f"databricks://{profile}")
        from databricks.sdk import WorkspaceClient

        user = WorkspaceClient(profile=profile).current_user.me().user_name
        mlflow.set_experiment(f"/Users/{user}/MLFoundry")
    else:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("MLFoundry")


def log_evaluation(split, metrics):
    # MLflow metrics are scalars. Store the matrix with its axis labels separately.
    mlflow.log_metrics({
        f"{split}_{key}": value for key, value in metrics.items() if key != "confusion_matrix"
    })
    mlflow.log_dict({
        "rows": ["actual_retained", "actual_churned"],
        "columns": ["predicted_retained", "predicted_churned"],
        "values": metrics["confusion_matrix"],
    }, f"{split}_confusion_matrix.json")


def log_pipeline(pipeline, X_train):
    # Infer the schema without uploading customer examples.
    sample = X_train.head(10)
    signature = infer_signature(sample, pipeline.predict(sample))
    packages = ["scikit-learn", "pandas", "numpy", "scipy", "cloudpickle", "xgboost-cpu"]
    return mlflow.sklearn.log_model(
        pipeline,
        name="pipeline",
        signature=signature,
        serialization_format="cloudpickle",
        pip_requirements=[f"{package}=={version(package)}" for package in packages],
    )
