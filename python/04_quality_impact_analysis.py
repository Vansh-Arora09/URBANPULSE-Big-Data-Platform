
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_DIR / "dataset" / "processed"
    / "september_quality_flags.parquet"
)


# --------------------------------------------------
# 2. START SPARK
# --------------------------------------------------

spark = (
    SparkSession.builder
    .appName("URBANPULSE - Quality Impact Analysis")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# --------------------------------------------------
# 3. LOAD QUALITY-FLAGGED DATA
# --------------------------------------------------

print("\n========== URBANPULSE ==========")
print("PHASE 2: QUALITY IMPACT ANALYSIS")
print("================================")

df = spark.read.parquet(str(INPUT_PATH))

print("\nTotal records:", df.count())


# --------------------------------------------------
# 4. DEFINE QUALITY FLAG COLUMNS
# --------------------------------------------------

flag_columns = [
    "flag_missing_pickup_timestamp",
    "flag_missing_dropoff_timestamp",
    "flag_non_positive_duration",
    "flag_duration_over_24h",
    "flag_zero_distance",
    "flag_distance_over_100_miles",
    "flag_negative_fare",
    "flag_negative_tip",
    "flag_negative_total",
    "flag_missing_passenger_count",
    "flag_non_positive_passenger_count",
    "flag_invalid_pickup_zone",
    "flag_invalid_dropoff_zone"
]


# --------------------------------------------------
# 5. COUNT FLAGS FOR EACH RECORD
# --------------------------------------------------

print("\nCalculating the number of flags per record...")

total_flags = sum(
    [F.col(column).cast("int") for column in flag_columns],
    F.lit(0)
)

df = df.withColumn(
    "total_quality_flags",
    total_flags
)


# --------------------------------------------------
# 6. OVERALL QUALITY IMPACT
# --------------------------------------------------

print("\nOVERALL DATA QUALITY SUMMARY")
print("-----------------------------")

df.select(
    F.count("*").alias("total_records"),

    F.sum(
        F.when(F.col("total_quality_flags") == 0, 1)
        .otherwise(0)
    ).alias("records_without_flags"),

    F.sum(
        F.when(F.col("total_quality_flags") >= 1, 1)
        .otherwise(0)
    ).alias("records_with_flags"),

    F.sum(
        F.when(F.col("total_quality_flags") > 1, 1)
        .otherwise(0)
    ).alias("records_with_multiple_flags")
).show(truncate=False)


# --------------------------------------------------
# 7. DISTRIBUTION OF FLAG COUNTS
# --------------------------------------------------

print("\nFLAG COUNT DISTRIBUTION")
print("-----------------------")

df.groupBy("total_quality_flags") \
    .count() \
    .orderBy("total_quality_flags") \
    .show(truncate=False)


# --------------------------------------------------
# 8. FINAL CHECK
# --------------------------------------------------

print("\nDATASET VALIDATION")

print("Total records:", df.count())

print(
    "Records with at least one flag:",
    df.filter(F.col("total_quality_flags") >= 1).count()
)

print("\n========== QUALITY IMPACT ANALYSIS COMPLETE ==========")

spark.stop()
