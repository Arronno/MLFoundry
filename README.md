# MLFoundry

MLFoundry is an MLOps project for predicting customer churn in telecommunications. The local workflow uses pandas to read the IBM Telco Customer Churn dataset and MLflow to record its size and checksum.

The planned pipeline uses PySpark and Delta Lake on Databricks for data processing, MLflow for model tracking and registration, and FastAPI for predictions.

## Local setup

The project uses Python 3.12 and uv. See the [dataset and tracking guide](data/README.md) for installation, source verification, and local MLflow commands.
