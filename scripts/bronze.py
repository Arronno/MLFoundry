"""Ingest the complete Telco CSV snapshot into a local Bronze Delta table."""

import os
from pathlib import Path

from delta import DeltaTable, configure_spark_with_delta_pip
from pyspark.sql import SparkSession, functions as F

SOURCE = Path("data/telco.csv")
BRONZE = "data/delta/bronze"


def main():
    # Spark 4.0 fails on the Codespaces Java 25 default. Keep explicit JDK overrides.
    java_dir = Path(os.environ.get("SDKMAN_DIR", "/usr/local/sdkman")) / "candidates/java"
    if os.environ.get("JAVA_HOME") in (None, "", str(java_dir / "current")):
        java = next(java_dir.glob("21.*/bin/java"), None)
        if java is not None:
            os.environ["JAVA_HOME"] = str(java.parents[1])

    builder = (
        SparkSession.builder.master("local[2]")
        .appName("MLFoundry Bronze")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.session.timeZone", "UTC")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    try:
        # Preserve source text, including whitespace in TotalCharges, until Silver.
        raw = spark.read.csv(str(SOURCE), header=True, inferSchema=False, mode="FAILFAST")
        bronze = raw.withColumn("_source_file", F.lit(SOURCE.name)).withColumn(
            "_ingested_at", F.current_timestamp()
        )

        # Each file is a full snapshot. Appending would duplicate customers on reruns.
        bronze.write.format("delta").mode("overwrite").save(BRONZE)

        table = DeltaTable.forPath(spark, BRONZE)
        table.history(1).select("version", "timestamp", "operation").show(truncate=False)
        print(f"Bronze rows: {table.toDF().count()}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
