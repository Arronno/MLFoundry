# MLFoundry

[![MLflow 3.18.1](https://img.shields.io/badge/MLflow-3.18.1-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](#mlflow-tracking)
[![Experiment tracking](https://img.shields.io/badge/Experiment_tracking-Databricks-006D77?style=for-the-badge)](data/README.md#verify-local-tracking)
[![Model registry](https://img.shields.io/badge/Model_registry-Unity_Catalog-006D77?style=for-the-badge)](#model-registry)

MLFoundry is a customer churn prediction project built around **MLflow**. The local pipeline records the identity of the IBM Telco dataset and uses PySpark to write raw Bronze, validated Silver, and ML-ready Gold snapshots to Delta Lake.

## Data pipeline

The [Databricks source notebook](scripts/medallion.py) publishes managed Bronze, Silver, and Gold tables in Unity Catalog. The [data guide](data/README.md#databricks-managed-tables) covers source upload, notebook execution, and validation. The local Spark commands reuse the same transformations. Training currently reads local Gold, even when MLflow logs to Databricks.

## MLflow tracking

Each `dataset-check` run in the **MLFoundry** experiment records the source file’s SHA-256 checksum, row count, and column count. Compare checksums across runs to detect changes that leave the dataset dimensions unchanged.

After [downloading the dataset](data/README.md#download-and-checksum-verification), run these commands from the repository root.

```bash
uv run scripts/check_tracking.py
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open port 5000 in Codespaces to inspect the run. The tracking database stays local.

## Technology stack

| Component | In use |
| --- | --- |
| Experiment tracking | ![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white) ![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white) |
| Model management | ![MLflow Model Registry](https://img.shields.io/badge/MLflow-Model_Registry-0194E2?logo=mlflow&logoColor=white) |
| Data processing | ![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white) ![PySpark](https://img.shields.io/badge/PySpark-E25A1C?logo=apachespark&logoColor=white) ![Delta Lake](https://img.shields.io/badge/Delta_Lake-007A87) |
| Training | ![scikit-learn](https://img.shields.io/badge/scikit--learn-166388?logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-356B45) |
| Prediction API | ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![Pydantic](https://img.shields.io/badge/Pydantic-E92063?logo=pydantic&logoColor=white) |
| Runtime and packaging | ![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![Java 21](https://img.shields.io/badge/Java-21-425466?logo=openjdk&logoColor=white) ![uv](https://img.shields.io/badge/uv-261230?logo=uv&logoColor=DE5FE9) |
| Version control | ![Git](https://img.shields.io/badge/Git-F05032?logo=git&logoColor=white) |
| Experiment tracking and registry host | ![Databricks Free Edition](https://img.shields.io/badge/Databricks-Free_Edition-FF3621?logo=databricks&logoColor=white) |
| Packaging and CI | ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white) |

## Model training

After building the [Gold feature table](data/README.md#local-gold-feature-table), run the CPU training workflow from the repository root. Omit `--gold-version` to use the latest snapshot.

```bash
uv run --locked --group spark --group training python -m src.training.train --gold-version 0
```

The workflow sorts the snapshot before a stratified 80/20 split with seed 42. Each training fold fits its own numeric scaler and one-hot encoder. The classifier with the highest pooled out-of-fold ROC-AUC across three folds is refitted on the full training split.

### Gold version 0 results

| Classifier | Setting | Out-of-fold ROC-AUC |
| --- | --- | ---: |
| Logistic regression | alpha = 10 | 0.8450 |
| Logistic regression | alpha = 1 | 0.8460 |
| XGBoost | max_depth = 3 | 0.8470 |
| XGBoost | max_depth = 5 | 0.8412 |

On 1,409 held-out customers, XGBoost with depth 3 achieved **0.8466 ROC-AUC**. At a 0.5 threshold, precision was 0.6380, recall was 0.5561 and F1 was 0.5943. It identified 208 of 374 churners and flagged 118 retained customers.

### Compare runs in MLflow

Open **MLFoundry** in the [tracking UI](#mlflow-tracking) and expand `training-gold-v0`. Select the four child runs and compare `validation_roc_auc`, `validation_precision`, `validation_recall`, and `validation_f1`. Each child records its model parameters, split settings, source Gold version, validation confusion matrix, and fitted preprocessing and classifier pipeline.

The parent records the selected child run ID and model URI. It reloads that pipeline for held-out evaluation and logs the test metrics and confusion matrix. Model registration is a separate step. Only load trusted pipeline artifacts because they use cloudpickle.

### Optional Databricks tracking

Training and Delta reads stay in the Codespace. With remote tracking enabled, the training command sends run metadata, metrics, confusion matrices, and fitted models to the workspace. The raw CSV and Delta tables stay local.

For token authentication, add `DATABRICKS_HOST` (workspace origin including HTTPS) and `DATABRICKS_TOKEN` (personal access token) as [Codespaces secrets](https://github.com/settings/codespaces) scoped to this repository. Stop and restart the Codespace to load them. Use the following command to log a new training run to Databricks.

```bash
uv run --locked --group spark --group training python -m src.training.train --gold-version 0 --databricks
```

Alternatively, use a named profile. Install the [Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install) and authenticate with [interactive OAuth](https://docs.databricks.com/aws/en/dev-tools/cli/authentication). Substitute your workspace URL for the placeholder and complete the browser sign-in.

```bash
databricks auth login --host https://YOUR-WORKSPACE-HOST --profile mlfoundry
databricks current-user me --profile mlfoundry
uv run --locked --group spark --group training python -m src.training.train --gold-version 0 --databricks-profile mlfoundry
```

Look for the **MLFoundry** experiment under your user folder in Databricks. Omit both Databricks options to log to local SQLite. Keep credentials outside the repository.

## Model registry

Run from the project root after training. Use the **parent** run ID printed by the training command, from the same tracking store as the registry. Only register runs you trust.

```bash
uv run --locked --group training python -m src.training.register --run-id YOUR_LOCAL_PARENT_RUN_ID
```

The command registers the selected pipeline as `mlfoundry_churn` in local SQLite. It compares both class probabilities against the original pipeline on the local Telco CSV before pointing `champion` to the verified version. This checks serialization fidelity. The held-out test metrics remain the measure of model performance.

- Open **Models → mlfoundry_churn** in the local MLflow UI to inspect versions and the champion alias.
- Each export under `models/mlfoundry_churn/<version>/` includes the pipeline and `metadata.json` with the source runs, Gold version, decision threshold and evaluation metrics. Keep the full directory together for offline inference.
- Repeating the command for the same parent reuses its version and reassigns the alias. Running it for an older parent can roll back the champion.

### Optional Unity Catalog registration

Use the Databricks training **parent** run ID and a writable catalog and schema. Check [Unity Catalog model permissions](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/) first. Both options assign the champion alias.

**Databricks notebook** — Import [register_model.py](notebooks/register_model.py) as a source notebook in the training workspace. Use a Python environment with MLflow 3. Run the first cell, fill in the parent run ID and target namespace widgets, then run the remaining cells. The notebook uses your workspace identity and verifies that the registered pipeline file matches the tracked artifact before promotion. This route does not export a copy to Codespaces.

**Codespaces CLI** — For registration and offline export, use a scoped token with `mlflow`, `unity-catalog`, and `files`. The script uses the Databricks SDK for artifact transfers. Add `--check-only` to inspect the run and version states without creating a version. This checks registry metadata only. An existing READY version from the selected run can be reused. After changing a Codespaces secret, stop and restart the Codespace. An interrupted upload can leave an unfinished version. Check the registry before retrying.

```bash
uv run --locked --group training python -m src.training.register --run-id YOUR_REMOTE_PARENT_RUN_ID --unity-catalog CATALOG.SCHEMA
```

Remote exports use `models/<catalog>.<schema>.mlfoundry_churn/<version>/`. Local and remote registries maintain independent versions.

## Prediction API

FastAPI loads the exported MLflow pipeline once at startup. The default export is `models/workspace.default.mlfoundry_churn/4`. To use another trusted export, set `MODEL_DIR` to the directory containing its `metadata.json` and restart the service. A new checkout needs an [exported model](#model-registry) because Git excludes model artifacts.

```bash
uv run --locked --group serving uvicorn src.serving.main:app --host 127.0.0.1 --port 8000
```

Open port 8000 privately in Codespaces and visit `/docs` for Swagger UI. From a second terminal, check readiness and submit the [sample customer](examples/customer.json).

```bash
curl http://127.0.0.1:8000/health
curl --json @examples/customer.json http://127.0.0.1:8000/predict
```

Example response from version 4

```json
{
  "churn_probability": 0.6981716752052307,
  "churn_prediction": true,
  "model_version": "4"
}
```

Send the 19 Gold predictors without customer ID or target. Missing fields, unsupported categories, extra fields and negative charges return HTTP 422. The prediction uses the threshold saved with the model. Inference runs locally without Spark or Databricks credentials.

## Docker

Build the API image from the repository root. Docker installs the locked serving dependencies and copies the API code. Model exports, datasets and credentials stay outside the image.

```bash
docker build -t mlfoundry-api:local .
export MODEL_DIR="$PWD/models/workspace.default.mlfoundry_churn/4"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --mount "type=bind,source=$MODEL_DIR,target=/model,readonly" \
  -p 127.0.0.1:8000:8000 mlfoundry-api:local
```

Set `MODEL_DIR` to your trusted export directory if its version differs. The container uses your user ID to read owner-only exports. Run the [prediction requests](#prediction-api) from another terminal. Stop the container with Ctrl+C.

## Continuous integration

[GitHub Actions](.github/workflows/ci.yml) checks Python syntax, builds the image using the lockfile, and validates the API routes and example request on pushes and pull requests. CI runs without a trained model or Databricks credentials. Use the local Docker commands above to check inference with a real export.

## Local setup

See the [dataset and tracking guide](data/README.md) for environment setup, source verification, and Bronze, Silver, and Gold pipeline commands.
