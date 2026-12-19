# MLFoundry

[![MLflow 3.18.1](https://img.shields.io/badge/MLflow-3.18.1-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](#mlflow-tracking)
[![Experiment tracking](https://img.shields.io/badge/Experiment_tracking-Local-006D77?style=for-the-badge)](data/README.md#verify-local-tracking)
[![Model registry](https://img.shields.io/badge/Model_registry-Planned-64748B?style=for-the-badge)](#technology-stack)

MLFoundry is a customer churn prediction project built around **MLflow**. The local pipeline records the identity of the IBM Telco dataset and uses PySpark to write raw Bronze, validated Silver, and ML-ready Gold snapshots to Delta Lake.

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
| Data processing | ![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white) ![PySpark](https://img.shields.io/badge/PySpark-E25A1C?logo=apachespark&logoColor=white) ![Delta Lake](https://img.shields.io/badge/Delta_Lake-007A87) |
| Runtime and packaging | ![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![Java 21](https://img.shields.io/badge/Java-21-425466?logo=openjdk&logoColor=white) ![uv](https://img.shields.io/badge/uv-261230?logo=uv&logoColor=DE5FE9) |
| Version control | ![Git](https://img.shields.io/badge/Git-F05032?logo=git&logoColor=white) |

| Component | Planned |
| --- | --- |
| Model management | ![MLflow Model Registry](https://img.shields.io/badge/MLflow-Model_Registry-0194E2?logo=mlflow&logoColor=white) |
| Training | ![scikit-learn](https://img.shields.io/badge/scikit--learn-166388?logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-356B45) |
| Cloud data platform | ![Databricks Free Edition](https://img.shields.io/badge/Databricks-Free_Edition-FF3621?logo=databricks&logoColor=white) |
| Prediction API | ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![Pydantic](https://img.shields.io/badge/Pydantic-E92063?logo=pydantic&logoColor=white) |
| Packaging and CI | ![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white) |

The planned training workflow will compare logistic regression and XGBoost runs in MLflow by ROC-AUC, then register the selected model together with its preprocessing pipeline.

## Local setup

See the [dataset and tracking guide](data/README.md) for environment setup, source verification, and Bronze, Silver, and Gold pipeline commands.
