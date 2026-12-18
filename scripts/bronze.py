"""Ingest the complete Telco CSV snapshot into a local Bronze Delta table."""

from pathlib import Path

from delta import DeltaTable
from pyspark.sql import functions as F

from local_spark import create_spark

SOURCE = Path("data/telco.csv")
BRONZE = "data/delta/bronze"


def main():
    spark = create_spark("Bronze")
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
