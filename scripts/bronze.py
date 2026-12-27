"""Ingest the complete Telco CSV snapshot into a local Bronze Delta table."""

from pathlib import Path

from delta import DeltaTable

from local_spark import create_spark
from medallion import read_bronze

SOURCE = Path("data/telco.csv")
BRONZE = "data/delta/bronze"


def main():
    spark = create_spark("Bronze")
    try:
        bronze = read_bronze(spark, str(SOURCE))

        # Each file is a full snapshot. Appending would duplicate customers on reruns.
        bronze.write.format("delta").mode("overwrite").save(BRONZE)

        table = DeltaTable.forPath(spark, BRONZE)
        table.history(1).select("version", "timestamp", "operation").show(truncate=False)
        print(f"Bronze rows: {table.toDF().count()}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
