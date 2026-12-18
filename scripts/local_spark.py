"""Shared local Spark configuration for Delta Lake scripts."""

import os
import sys
from pathlib import Path

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession


def create_spark(stage: str) -> SparkSession:
    # Python workers must use the same interpreter version as the local driver.
    os.environ["PYSPARK_PYTHON"] = sys.executable

    # Spark 4.0 fails on the Codespaces Java 25 default. Keep explicit JDK overrides.
    java_dir = Path(os.environ.get("SDKMAN_DIR", "/usr/local/sdkman")) / "candidates/java"
    if os.environ.get("JAVA_HOME") in (None, "", str(java_dir / "current")):
        java = next(java_dir.glob("21.*/bin/java"), None)
        if java is not None:
            os.environ["JAVA_HOME"] = str(java.parents[1])

    builder = (
        SparkSession.builder.master("local[2]")
        .appName(f"MLFoundry {stage}")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "4")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()
