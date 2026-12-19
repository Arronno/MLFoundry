"""Publish a versioned feature table from a validated Silver snapshot."""

from delta import DeltaTable
from pyspark.sql import DataFrame, functions as F

from local_spark import create_spark

SILVER = "data/delta/silver"
GOLD = "data/delta/gold"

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


def main():
    spark = create_spark("Gold")
    try:
        # Pin the read to the same version recorded in the Gold transaction.
        version = DeltaTable.forPath(spark, SILVER).history(1).first()["version"]
        customers = spark.read.format("delta").option("versionAsOf", version).load(SILVER)
        features = build_features(customers).cache()
        counts = {row.Churn: row["count"] for row in features.groupBy("Churn").count().collect()}
        if set(counts) != {0, 1}:
            raise ValueError(f"Expected both churn classes and no unknown labels, got {counts}")

        (
            features.write.format("delta")
            .mode("overwrite")
            .option("userMetadata", f"Silver version {version}")
            .save(GOLD)
        )
        table = DeltaTable.forPath(spark, GOLD)
        table.history(1).select("version", "timestamp", "userMetadata").show(truncate=False)
        print(f"Gold rows: {sum(counts.values())} (retained: {counts[0]}, churned: {counts[1]})")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
