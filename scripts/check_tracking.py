"""Run from the project root with uv run scripts/check_tracking.py."""

from hashlib import sha256
from pathlib import Path

import mlflow
import pandas as pd


def main():
    path = Path("data/telco.csv")
    customers = pd.read_csv(path)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("MLFoundry")
    with mlflow.start_run(run_name="dataset-check") as run:
        # Hash the original CSV so runs can detect changes even when row counts match
        mlflow.log_param("dataset_sha256", sha256(path.read_bytes()).hexdigest())
        mlflow.log_metric("rows", len(customers))
        mlflow.log_metric("columns", len(customers.columns))
    print(f"Recorded MLFoundry run {run.info.run_id}")


if __name__ == "__main__":
    main()
