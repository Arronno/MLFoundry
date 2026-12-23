"""Register and export the selected pipeline from a trusted MLFoundry parent run."""

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient


MODEL = "mlfoundry_churn"


def selected_pipeline(client, parent):
    if parent.info.status != "FINISHED" or "test_roc_auc" not in parent.data.metrics:
        raise ValueError("Provide a completed training parent run with test results.")
    child = client.get_run(parent.data.tags["selected_run_id"])
    if (
        child.info.status != "FINISHED"
        or child.data.tags.get("mlflow.parentRunId") != parent.info.run_id
        or child.data.metrics["validation_roc_auc"] != parent.data.metrics["best_validation_roc_auc"]
    ):
        raise ValueError("Selected run does not match the parent's validation result.")

    # Resolve the logged model through MLflow before loading any serialized code.
    uri = parent.data.tags["model_uri"]
    model = client.get_logged_model(uri.removeprefix("models:/"))
    if model.source_run_id != child.info.run_id or model.name != "pipeline":
        raise ValueError("The saved pipeline does not belong to the selected run.")
    return uri


def verify_export(uri, artifact):
    # Compare all rows, including new customers with zero accumulated charges.
    sample = pd.read_csv("data/telco.csv").drop(columns=["customerID", "Churn"])
    sample["TotalCharges"] = pd.to_numeric(sample["TotalCharges"].str.strip().replace("", None))
    sample.loc[sample["tenure"].eq(0) & sample["TotalCharges"].isna(), "TotalCharges"] = 0
    original = mlflow.sklearn.load_model(uri)
    sample = sample[list(original.feature_names_in_)]
    expected = original.predict_proba(sample)

    restored = mlflow.sklearn.load_model(str(artifact))
    np.testing.assert_allclose(restored.predict_proba(sample), expected, rtol=1e-7, atol=1e-9)
    print(f"Verified {len(sample)} probability pairs")


def export_pipeline(uri, destination, metadata):
    if destination.exists():
        saved = json.loads((destination / "metadata.json").read_text())
        if saved["parent_run_id"] != metadata["parent_run_id"]:
            raise ValueError("Export directory belongs to a different training run.")
        verify_export(uri, destination / saved["artifact"])
        return

    # Keep incomplete downloads out of the serving path.
    with TemporaryDirectory(dir=destination.parent) as staging:
        path = Path(staging)
        registered = f"models:/{metadata['name']}/{metadata['version']}"
        artifact = mlflow.artifacts.download_artifacts(artifact_uri=registered, dst_path=staging)
        verify_export(uri, artifact)
        metadata["artifact"] = str(Path(artifact).resolve().relative_to(path.resolve()))
        (path / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        path.rename(destination)


def find_ready_version(name, source_run_id):
    """Inspect registry metadata without opening unfinished artifact directories."""
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.errors import NotFound

    workspace = WorkspaceClient()
    print("Checking Unity Catalog schema...")
    workspace.schemas.get(name.rsplit(".", 1)[0])
    try:
        print("Reading model version metadata...")
        versions = list(workspace.model_versions.list(full_name=name))
    except NotFound:
        versions = []

    ready = []
    for version in versions:
        print(f"Version {version.version}: {version.status.value}")
        if version.status.value == "READY" and version.run_id == source_run_id:
            ready.append(version.version)
    return str(max(ready)) if ready else None


def register(run_id, namespace=None, *, check_only=False):
    if namespace and not re.fullmatch(r"[\w-]+\.[\w-]+", namespace):
        raise ValueError("Use catalog.schema for --unity-catalog")
    if namespace:
        if not os.getenv("DATABRICKS_TOKEN") or not os.getenv("DATABRICKS_HOST"):
            raise ValueError("Set DATABRICKS_HOST and DATABRICKS_TOKEN in Codespaces.")
        os.environ["MLFLOW_USE_DATABRICKS_SDK_MODEL_ARTIFACTS_REPO_FOR_UC"] = "True"
    # Registration reads an existing run by ID. It never needs to create an experiment.
    mlflow.set_tracking_uri("databricks" if namespace else "sqlite:///mlflow.db")
    mlflow.set_registry_uri("databricks-uc" if namespace else mlflow.get_tracking_uri())
    client = MlflowClient()
    print("Checking training run and selected pipeline...")
    parent = client.get_run(run_id)
    uri = selected_pipeline(client, parent)
    name = f"{namespace}.{MODEL}" if namespace else MODEL
    metadata = {
        "name": name, "parent_run_id": run_id, "source_run_id": parent.data.tags["selected_run_id"],
        "selected_model": parent.data.tags["selected_model"],
        "gold_version": parent.data.params["gold_version"],
        "threshold": float(parent.data.params["threshold"]),
        "metrics": parent.data.metrics,
    }
    # Reuse a version on retries, including after an interrupted download.
    tag = f"registry_version_{name}"
    version = parent.data.tags.get(tag)
    if namespace:
        ready = find_ready_version(name, metadata["source_run_id"])
        version = version or ready
    if check_only:
        print(f"Selected: {metadata['selected_model']}. Registry: {name}.")
        print(f"Reusable version: {version or 'none'}. No changes made.")
        return

    root = Path("models") / name
    root.mkdir(parents=True, exist_ok=True)
    if not version:
        version = str(mlflow.register_model(uri, name).version)
    metadata["version"] = version
    destination = root / version
    registered = client.get_model_version(name, version)
    if registered.status != "READY" or registered.run_id != metadata["source_run_id"]:
        raise ValueError("Registry version does not match the selected training run.")
    if not parent.data.tags.get(tag):
        client.set_tag(run_id, tag, version)
    export_pipeline(uri, destination, metadata)

    # Promote only after verifying the offline artifact.
    client.set_registered_model_alias(name, "champion", version)
    champion = client.get_model_version_by_alias(name, "champion")
    if str(champion.version) != version:
        raise RuntimeError("Champion alias verification failed")
    print(f"models:/{name}@champion -> version {version} ({destination})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True, help="Trusted training parent run ID")
    parser.add_argument("--unity-catalog", metavar="CATALOG.SCHEMA", help="Use Databricks tracking and registry")
    parser.add_argument("--check-only", action="store_true", help="Inspect run and versions without writing")
    args = parser.parse_args()
    register(args.run_id, args.unity_catalog, check_only=args.check_only)
