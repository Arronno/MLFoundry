# IBM Telco Customer Churn dataset

Run these commands from the repository root in Codespaces. Keep the [original IBM Telco CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) unchanged. Git ignores local datasets.

## Download and checksum verification

```bash
uv sync --locked
mkdir -p data
curl -fsSL https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv -o data/telco.csv
echo '16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91  data/telco.csv' | sha256sum -c -
```

If the checksum changes, investigate the source revision before comparing results.

## Data profile

The verified CSV contains 7,043 rows and 21 columns, with one row per customer ID. The target column, `Churn`, contains 1,869 `Yes` values (26.54%) and 5,174 `No` values (73.46%).

### Data quality

Pandas infers 18 string columns, two integers (`SeniorCitizen` and `tenure`) and one float (`MonthlyCharges`). It reports no null values with the default CSV settings.

`TotalCharges` loads as text because 11 entries contain only whitespace. All 11 customers have zero tenure. Check for these entries explicitly before numeric conversion.

```python
import pandas as pd

df = pd.read_csv("data/telco.csv")
blank_charges = df["TotalCharges"].str.strip().eq("")
print(df.loc[blank_charges, "tenure"].value_counts())
```

## Verify local tracking

```bash
uv run scripts/check_tracking.py
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open port 5000 privately in Codespaces and select **MLFoundry → dataset-check**. Check the row and column counts and the file checksum. Each invocation creates a new run. The local database is ignored by Git. Stop the UI with Ctrl+C.

## Databricks managed tables

The [standalone PySpark notebook](../scripts/medallion.py) uses the Spark session provided by Databricks. Use a serverless Python environment with PySpark 4 or later. Run one ingestion at a time. Each execution replaces the current snapshots in the three named tables and retains Delta history.

1. For a fresh workspace, create the schema and managed volume below in a SQL cell. In Catalog Explorer, upload the verified `data/telco.csv` to `/Volumes/workspace/mlfoundry/raw/telco.csv`. Skip this step if the verified file already exists.
2. In Workspace, import `scripts/medallion.py` as a Python source notebook. Select serverless compute and **Run all**. No repository checkout, API token, or local Spark setup is required inside the notebook.
3. Inspect the printed Delta versions and verify the counts in Catalog Explorer or a SQL cell. Each downstream write records the source table and version in its Delta commit metadata.

```sql
CREATE SCHEMA IF NOT EXISTS workspace.mlfoundry;
CREATE VOLUME IF NOT EXISTS workspace.mlfoundry.raw;
```

| Managed Delta table | Rows | Columns |
| --- | ---: | ---: |
| `workspace.mlfoundry.telco_bronze` | 7,043 | 23 |
| `workspace.mlfoundry.telco_silver` | 7,043 | 23 |
| `workspace.mlfoundry.telco_gold` | 7,043 | 20 |

```sql
SELECT Churn, count(*) AS customers
FROM workspace.mlfoundry.telco_gold
GROUP BY Churn ORDER BY Churn;

DESCRIBE HISTORY workspace.mlfoundry.telco_gold LIMIT 1;
```

The notebook checks the row and class counts for this IBM snapshot. Review these expectations before using a different dataset. Local and Unity Catalog Delta versions are independent.

## Local Bronze ingestion

Run the ingestion command from the project root. The script selects Java 21 from SDKMAN when Codespaces uses its default Java path. This selection applies only to the ingestion process. If Java 21 is installed elsewhere, set `JAVA_HOME` to its installation directory.

```bash
uv run --locked --group spark scripts/bronze.py
```

The first run downloads Spark and the Delta Lake libraries. The script reads all 21 CSV fields as strings and adds `_source_file` and `_ingested_at` (UTC). It preserves whitespace in `TotalCharges` for cleaning in Silver.

The Delta table at `data/delta/bronze` holds the latest complete snapshot. Each successful write creates a new version. With the verified CSV, the row count should remain 7,043 across runs. Git ignores the local table and its transaction log.

## Local Silver transformation

After Bronze ingestion, run the following command from the project root.

```bash
uv run --locked --group spark scripts/silver.py
```

The script reads the latest Bronze snapshot, trims surrounding spaces from customer fields and retains the ingestion metadata. It converts `tenure` and `SeniorCitizen` to integers and both charge columns to `decimal(12,2)`.

For customers with zero tenure, the pipeline assumes a missing or blank `TotalCharges` means zero accumulated charges. This affects 11 rows in the verified dataset. Bronze retains the original values.

Silver collapses identical rows after conversion. Conflicting records for a customer ID stop the write. The script also rejects empty snapshots, missing or blank IDs, labels outside `Yes` and `No`, invalid senior flags, and missing, malformed or negative tenure or charges after cleaning.

A successful run replaces the current snapshot at `data/delta/silver`. The verified dataset should yield 7,043 unique customers.

## Local Gold feature table

After Silver validation, publish the training snapshot from the project root.

```bash
uv run --locked --group spark scripts/gold.py
```

The script reads a specific Silver version and records it in the Gold Delta commit metadata. Each run replaces the current snapshot at `data/delta/gold`. Use the printed **Gold version** to identify the training snapshot in MLflow.

| Fields | Gold type | Role |
| --- | --- | --- |
| 15 categorical predictors listed in [medallion.py](../scripts/medallion.py) | String | Customer, service, contract, and billing categories |
| `SeniorCitizen`, `tenure` | Integer | Binary indicator and months of service |
| `MonthlyCharges`, `TotalCharges` | Double | Numeric inputs for pandas and scikit-learn |
| `Churn` | Integer | Target only. Retained customers map to 0 and churned customers to 1. |

Gold excludes customer IDs and ingestion metadata. Different customers can share the same features, so Gold preserves repeated combinations. The verified snapshot contains 5,174 retained and 1,869 churned customers. Publication requires both classes and rejects unknown or missing labels.

For training, separate `Churn` from the 19 predictors and create a stratified split. Fit encoders, scalers, and any imputers within the training folds to avoid leakage.
