"""Clean and validate the current Bronze snapshot before publishing Silver."""

from delta import DeltaTable

from local_spark import create_spark
from medallion import clean_customers, validate

BRONZE = "data/delta/bronze"
SILVER = "data/delta/silver"


def main():
    spark = create_spark("Silver")
    try:
        raw = spark.read.format("delta").load(BRONZE)
        customers = clean_customers(raw).cache()
        rows = validate(customers)
        customers.write.format("delta").mode("overwrite").save(SILVER)
        table = DeltaTable.forPath(spark, SILVER)
        table.history(1).select("version", "timestamp", "operation").show(truncate=False)
        print(f"Silver rows: {rows}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
