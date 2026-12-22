"""MLflow tracking for local and Databricks training runs."""

import os
from importlib.metadata import version

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature


def configure_tracking(profile=None, *, databricks=False):
    if not (profile or databricks):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("MLFoundry")
        return

    from databricks.sdk import WorkspaceClient

    if databricks:
        missing = [key for key in ("DATABRICKS_HOST", "DATABRICKS_TOKEN") if not os.getenv(key)]
        if missing:
            raise ValueError(f"Missing Codespaces secrets: {', '.join(missing)}")

    # The SDK and MLflow read the same credentials without embedding them in a URI.
    mlflow.set_tracking_uri(f"databricks://{profile}" if profile else "databricks")
    user = WorkspaceClient(profile=profile).current_user.me().user_name
    mlflow.set_experiment(f"/Users/{user}/MLFoundry")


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
