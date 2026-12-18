"""Clean and validate the current Bronze snapshot before publishing Silver."""

from delta import DeltaTable
from pyspark.sql import DataFrame, functions as F

from local_spark import create_spark

BRONZE = "data/delta/bronze"
SILVER = "data/delta/silver"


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
