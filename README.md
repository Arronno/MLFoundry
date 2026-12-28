# MLFoundry

[![MLflow 3.18.1](https://img.shields.io/badge/MLflow-3.18.1-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](#mlflow-tracking)
[![Experiment tracking](https://img.shields.io/badge/Experiment_tracking-Databricks-006D77?style=for-the-badge)](#mlflow-tracking)
[![Model registry](https://img.shields.io/badge/Model_registry-Unity_Catalog-006D77?style=for-the-badge)](#model-registry)

MLFoundry predicts customer churn from 19 telecom service and billing features. **MLflow** connects each model to its training run, validation results, and fitted preprocessing pipeline. FastAPI serves the exported champion without a live Databricks or Spark connection.

On the IBM Telco dataset, XGBoost with depth 3 scored **0.8466 held-out ROC-AUC**. At a 0.5 threshold it identified 208 of 374 churners and flagged 118 retained customers.

[Local setup](#local-setup) · [Model comparison](#model-training) · [Databricks](#optional-databricks-tracking) · [Prediction API](#prediction-api) · [Docker](#docker)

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

## Architecture

```mermaid
flowchart TD
    CSV[IBM Telco CSV] --> Local[Local Spark · Bronze → Silver → Gold]
    CSV --> Volume[Unity Catalog volume]
    Volume --> Managed[Databricks · managed Bronze → Silver → Gold]
    Local --> Train[Stratified split and three-fold validation]
    Train --> LR[Logistic regression]
    Train --> XGB[XGBoost]
    LR --> Runs[MLflow · parent run and four candidates]
    XGB --> Runs
    Runs --> Select[Select by validation ROC-AUC and evaluate on held-out data]
    Select --> Registry[MLflow Model Registry · local or Unity Catalog]
    Registry --> Export[Verified pipeline export]
    Export --> API[FastAPI · Python or Docker]
    Request[Customer JSON] --> API
    API --> Response[Churn probability, label and version]
```

The [Databricks notebook](scripts/medallion.py) and the local Spark scripts share the same transformations. Training reads **local Gold**. The [managed tables](data/README.md#databricks-managed-tables) support SQL analysis in Databricks and have their own Delta version history.

## Local setup

Use Python 3.12, uv and Java 21. Run the commands from the repository root in a Linux shell or Codespaces. No cloud credentials are needed for this path. The first run downloads Python packages and Delta Lake JARs.

### Build the Delta tables

Follow the [CSV download and checksum instructions](data/README.md#download-and-checksum-verification) to create `data/telco.csv`. Set `JAVA_HOME` to your Java 21 installation if it is outside SDKMAN.

```bash
uv sync --locked --group spark --group training --group serving
source .venv/bin/activate
python scripts/check_tracking.py
python scripts/bronze.py
python scripts/silver.py
python scripts/gold.py
```

| Layer | Rows | Columns | Transformation |
| --- | ---: | ---: | --- |
| Bronze | 7,043 | 23 | Preserve the source text and add file and ingestion metadata. |
| Silver | 7,043 | 23 | Validate IDs and labels, cast numeric fields, and handle 11 blank charges for customers with zero tenure. |
| Gold | 7,043 | 20 | Keep 19 predictors and encode churn as 1 for Yes and 0 for No. |

See the [data guide](data/README.md) for the cleaning assumptions and expected class counts.

### Train, register and serve

```bash
python -m src.training.train --gold-version 0
```

Use the printed **parent run ID** below. On a fresh local registry the first export is version 1. For subsequent registrations, use the directory printed by the registration command.

```bash
python -m src.training.register --run-id YOUR_LOCAL_PARENT_RUN_ID
export MODEL_DIR="$PWD/models/mlfoundry_churn/1"
uvicorn src.serving.main:app --host 127.0.0.1 --port 8000
```

From a second terminal, send the [sample customer](examples/customer.json).

```bash
curl --json @examples/customer.json http://127.0.0.1:8000/predict
```

Expect a churn probability near 0.6982 and a positive prediction. The response reports the exported version. Local version 1 and Unity Catalog version 4 belong to independent registries.

## MLflow tracking

Each `dataset-check` run in the **MLFoundry** experiment records the source file’s SHA-256 checksum, row count, and column count. Compare checksums across runs to detect changes that leave the dataset dimensions unchanged.

Start the local tracking UI in another terminal.

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open port 5000 privately in Codespaces. Runs logged to Databricks appear in the workspace's Experiments view.

## Model training

The local setup uses Gold version 0 to reproduce the benchmark. Omit `--gold-version` to use the latest local snapshot.

The workflow sorts the snapshot before a stratified 80/20 split with seed 42. Each training fold fits its own numeric scaler and one-hot encoder. Each candidate is refitted on the full training split for artifact logging. Only the pipeline with the highest pooled out-of-fold ROC-AUC is evaluated on the test split.

### Gold version 0 results

| Classifier | Setting | Out-of-fold ROC-AUC |
| --- | --- | ---: |
| Logistic regression | alpha = 10 | 0.8450 |
| Logistic regression | alpha = 1 | 0.8460 |
| XGBoost | max_depth = 3 | 0.8470 |
| XGBoost | max_depth = 5 | 0.8412 |

The winning model led logistic regression by less than 0.001 ROC-AUC. The held-out set contained 1,409 customers. At the 0.5 threshold, precision was **0.6380**, recall **0.5561**, and F1 **0.5943**.

| Actual outcome | Predicted retained | Predicted churn |
| --- | ---: | ---: |
| Retained | 917 | 118 |
| Churn | 166 | 208 |

### Compare runs in MLflow

Open **MLFoundry** in the [tracking UI](#mlflow-tracking) and expand `training-gold-v0`. Select the four child runs and compare `validation_roc_auc`, `validation_precision`, `validation_recall`, and `validation_f1`. Each child records its model parameters, split settings, source Gold version, validation confusion matrix, and fitted preprocessing and classifier pipeline.

The parent records the selected child run ID and model URI. It reloads that pipeline for held-out evaluation and logs the test metrics and confusion matrix. Model registration is a separate step. Only load trusted pipeline artifacts because they use cloudpickle.

![Local MLflow parent run showing held-out metrics, the Gold version, and all four child runs](docs/images/mlflow-training.png)

### Optional Databricks tracking

Training and Delta reads stay in the Codespace. With remote tracking enabled, the training command sends run metadata, metrics, confusion matrices, and fitted models to the workspace. The tracking command does not upload the source CSV or Delta tables.

For token authentication, add `DATABRICKS_HOST` (workspace origin including HTTPS) and `DATABRICKS_TOKEN` (personal access token) as [Codespaces secrets](https://github.com/settings/codespaces) scoped to this repository. Stop and restart the Codespace to load them. The tracking token needs the `mlflow` scope.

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

![Local MLflow registry showing the champion alias on version 1](docs/images/mlflow-registry.png)

### Optional Unity Catalog registration

Use the Databricks training **parent** run ID and a writable catalog and schema. Check [Unity Catalog model permissions](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/) first. Both options assign the champion alias.

**Databricks notebook** — Import [register_model.py](notebooks/register_model.py) as a source notebook in the training workspace. Use a Python environment with MLflow 3. Run the first cell, fill in the parent run ID and target namespace widgets, then run the remaining cells. The notebook uses your workspace identity and verifies that the registered pipeline file matches the tracked artifact before promotion. This route does not export a copy to Codespaces.

**Codespaces CLI** — For registration and offline export, use a scoped token with `mlflow`, `unity-catalog`, and `files`. The script uses the Databricks SDK for artifact transfers. Add `--check-only` to inspect the run and version states without creating a version. This checks registry metadata only. An existing READY version from the selected run can be reused. An interrupted upload can leave an unfinished version. Check the registry before retrying.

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
export MODEL_DIR="${MODEL_DIR:-$PWD/models/workspace.default.mlfoundry_churn/4}"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --mount "type=bind,source=$MODEL_DIR,target=/model,readonly" \
  -p 127.0.0.1:8000:8000 mlfoundry-api:local
```

Set `MODEL_DIR` to your trusted export directory if its version differs. The container uses your user ID to read owner-only exports. Run the [prediction requests](#prediction-api) from another terminal. Stop the container with Ctrl+C.

## Continuous integration

[GitHub Actions](.github/workflows/ci.yml) checks Python syntax, builds the image using the lockfile, and validates the API routes and example request on pushes and pull requests. CI runs without a trained model or Databricks credentials. Use the local Docker commands above to check inference with a real export.
