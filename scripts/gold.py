"""Publish a versioned feature table from a validated Silver snapshot."""

from delta import DeltaTable

from local_spark import create_spark
from medallion import build_features, churn_counts

SILVER = "data/delta/silver"
GOLD = "data/delta/gold"


def main():
    spark = create_spark("Gold")
    try:
        # Pin the read to the same version recorded in the Gold transaction.
        version = DeltaTable.forPath(spark, SILVER).history(1).first()["version"]
        customers = spark.read.format("delta").option("versionAsOf", version).load(SILVER)
        features = build_features(customers).cache()
        counts = churn_counts(features)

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
