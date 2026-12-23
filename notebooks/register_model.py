# Databricks notebook source
# Run in the same workspace as the trusted MLFoundry training experiment.
from hashlib import sha256
from pathlib import Path

import mlflow
from mlflow import MlflowClient

dbutils.widgets.text("parent_run_id", "", "Training parent run ID")
dbutils.widgets.text("namespace", "workspace.default", "Catalog and schema")

# COMMAND ----------

def register_winner(run_id, namespace):
    # Use the notebook user's workspace identity. No Codespaces token is needed.
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    client = MlflowClient()
    parent = client.get_run(run_id)
    if parent.info.status != "FINISHED" or "test_roc_auc" not in parent.data.metrics:
        raise ValueError("Select a completed MLFoundry training parent run.")
    child = client.get_run(parent.data.tags["selected_run_id"])
    uri = parent.data.tags["model_uri"]
    model = client.get_logged_model(uri.removeprefix("models:/"))
    if (
        child.info.status != "FINISHED"
        or child.data.tags.get("mlflow.parentRunId") != run_id
        or model.source_run_id != child.info.run_id
        or model.name != "pipeline"
        or child.data.metrics["validation_roc_auc"] != parent.data.metrics["best_validation_roc_auc"]
    ):
        raise ValueError("Pipeline does not match the selected validation winner.")

    name = f"{namespace}.mlfoundry_churn"
    tag = f"registry_version_{name}"
    version = parent.data.tags.get(tag)
    if not version:
        # A failed upload can leave an unfinished version. Only reuse READY versions.
        matches = client.search_model_versions(f"run_id = '{child.info.run_id}'")
        ready = [v for v in matches if v.name == name and v.status == "READY"]
        if ready:
            version = max(ready, key=lambda v: int(v.version)).version
        else:
            version = mlflow.register_model(uri, name).version
        client.set_tag(run_id, tag, str(version))

    registered = client.get_model_version(name, version)
    if registered.status != "READY" or registered.run_id != child.info.run_id:
        raise ValueError("Registered version is not ready or belongs to another run.")

    # Verify the serialized pipeline without importing the training environment.
    def digest(model_uri):
        folder = mlflow.artifacts.download_artifacts(artifact_uri=model_uri)
        return sha256((Path(folder) / "model.pkl").read_bytes()).digest()

    if digest(uri) != digest(f"models:/{name}/{version}"):
        raise ValueError("Pipeline files differ. Champion was left unchanged.")
    client.set_registered_model_alias(name, "champion", version)
    champion = client.get_model_version_by_alias(name, "champion")
    if str(champion.version) != str(version):
        raise RuntimeError("Champion verification failed")
    print(f"models:/{name}@champion -> version {version}")


# COMMAND ----------

parent_id = dbutils.widgets.get("parent_run_id").strip()
if not parent_id:
    raise ValueError("Fill in the Training parent run ID widget and rerun this cell.")
register_winner(parent_id, dbutils.widgets.get("namespace").strip())
