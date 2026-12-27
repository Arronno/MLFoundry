# Databricks notebook source
"""Publish the IBM Telco snapshot to managed Delta tables in Unity Catalog."""

from pyspark.sql import DataFrame, SparkSession, functions as F

# COMMAND ----------

def read_bronze(session: SparkSession, source: str) -> DataFrame:
    # Keep source text intact, including whitespace in TotalCharges.
    raw = session.read.csv(source, header=True, inferSchema=False, mode="FAILFAST")
    return raw.withColumn("_source_file", F.lit(source.split("/")[-1])).withColumn(
        "_ingested_at", F.current_timestamp()
    )


# COMMAND ----------

def clean_customers(raw: DataFrame) -> DataFrame:
    # Bronze stores the original customer fields as strings. Leave metadata intact.
    customers = raw.select(
        *(F.trim(name).alias(name) if not name.startswith("_") else F.col(name)
          for name in raw.columns)
    )
    customers = customers.withColumns({
        "tenure": F.col("tenure").try_cast("int"),
        "SeniorCitizen": F.col("SeniorCitizen").try_cast("int"),
        "MonthlyCharges": F.col("MonthlyCharges").try_cast("decimal(12,2)"),
    })

    # Assume no accumulated charges only for new customers with a blank total.
    total = F.col("TotalCharges")
    new_customer = (F.col("tenure") == 0) & (total.isNull() | (total == ""))
    return customers.withColumn(
        "TotalCharges", F.when(new_customer, "0").otherwise(total).try_cast("decimal(12,2)")
    ).dropDuplicates()


def validate(customers: DataFrame) -> int:
    valid = (
        (F.length("customerID") > 0)
        & F.col("Churn").isin("Yes", "No")
        & F.col("SeniorCitizen").isin(0, 1)
        & (F.col("tenure") >= 0)
        & (F.col("MonthlyCharges") >= 0)
        & (F.col("TotalCharges") >= 0)
    )
    # Failed casts produce nulls. Count only rows that explicitly pass every rule.
    stats = customers.agg(
        F.count("*").alias("rows"),
        F.count_if(valid).alias("valid_rows"),
        F.countDistinct("customerID").alias("ids"),
    ).first()
    if not stats.rows or stats.rows != stats.valid_rows:
        raise ValueError(f"Silver validation failed: {stats.valid_rows}/{stats.rows} valid rows")
    if stats.ids != stats.rows:
        raise ValueError("Conflicting records for the same customerID")
    return stats.rows


# COMMAND ----------

# An explicit list keeps identifiers and future operational columns out of training.
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def build_features(customers: DataFrame) -> DataFrame:
    # Keep unknown labels null so validation catches them before publication.
    target = F.when(F.col("Churn") == "Yes", 1).when(F.col("Churn") == "No", 0)
    return customers.select(
        *CATEGORICAL,
        "SeniorCitizen",
        "tenure",
        # Doubles load as numeric columns in pandas instead of Decimal objects.
        F.col("MonthlyCharges").cast("double").alias("MonthlyCharges"),
        F.col("TotalCharges").cast("double").alias("TotalCharges"),
        target.alias("Churn"),
    )


def churn_counts(features: DataFrame) -> dict:
    counts = {row.Churn: row["count"] for row in features.groupBy("Churn").count().collect()}
    if set(counts) != {0, 1}:
        raise ValueError(f"Expected both churn classes and no unknown labels, got {counts}")
    return counts


# COMMAND ----------

def publish(frame, table, lineage):
    # Each layer is a full snapshot. Delta retains the earlier versions on reruns.
    frame.write.format("delta").mode("overwrite").option("userMetadata", lineage).saveAsTable(table)
    version = frame.sparkSession.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]
    print(f"{table} version {version}")
    return version


def run_pipeline(session, source, namespace):
    bronze = f"{namespace}.telco_bronze"
    silver = f"{namespace}.telco_silver"
    gold = f"{namespace}.telco_gold"

    raw = read_bronze(session, source)
    if len(raw.columns) != 23 or raw.count() != 7043:
        raise ValueError("Expected the verified 7,043-row, 21-column IBM CSV.")
    bronze_version = publish(raw, bronze, source)

    # Read the committed versions so downstream tables have traceable inputs.
    snapshot = session.read.option("versionAsOf", bronze_version).table(bronze)
    customers = clean_customers(snapshot)
    rows = validate(customers)
    if rows != 7043:
        raise ValueError(f"Unexpected customer count after cleaning: {rows}")
    silver_version = publish(customers, silver, f"{bronze} version {bronze_version}")

    snapshot = session.read.option("versionAsOf", silver_version).table(silver)
    features = build_features(snapshot)
    counts = churn_counts(features)
    if counts != {0: 5174, 1: 1869}:
        raise ValueError(f"Unexpected churn counts for this snapshot: {counts}")
    gold_version = publish(features, gold, f"{silver} version {silver_version}")
    print(f"Gold: {rows} customers, {len(features.columns) - 1} predictors, {counts[1]} churned")
    return gold_version


# COMMAND ----------

if __name__ == "__main__":
    # Unity Catalog paths require the existing Databricks session.
    session = globals().get("spark")
    if session is None:
        session = SparkSession.getActiveSession()
    if session is None:
        raise RuntimeError("Attach the Databricks notebook to serverless compute and run all cells.")
    run_pipeline(session, "/Volumes/workspace/mlfoundry/raw/telco.csv", "workspace.mlfoundry")
