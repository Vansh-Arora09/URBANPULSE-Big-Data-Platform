
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_DIR / "dataset" / "processed" /
    "september_cohort.parquet"
)

OUTPUT_PATH = (
    PROJECT_DIR / "dataset" / "processed" /
    "september_quality_flags.parquet"
)


# --------------------------------------------------
# 2. START SPARK
# --------------------------------------------------

spark = (
    SparkSession.builder
    .appName("URBANPULSE - Data Quality Flags")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# --------------------------------------------------
# 3. LOAD SEPTEMBER COHORT
# --------------------------------------------------

print("\n========== URBANPULSE ==========")
print("PHASE 2: DATA QUALITY ANALYSIS")
print("================================")

df = spark.read.parquet(str(INPUT_PATH))

print("\nLoaded September cohort.")
print("Total records:", df.count())


# --------------------------------------------------
# 4. CALCULATE TRIP DURATION
# --------------------------------------------------

print("\nCalculating trip duration...")

df = df.withColumn(
    "trip_duration_seconds",
    F.timestamp_diff(
        "SECOND",
        F.col("tpep_pickup_datetime"),
        F.col("tpep_dropoff_datetime")
    )
)


# --------------------------------------------------
# 5. CREATE DATA QUALITY FLAGS
# --------------------------------------------------

print("\nCreating data quality flags...")

df = (
    df
    .withColumn(
        "flag_missing_pickup_timestamp",
        F.col("tpep_pickup_datetime").isNull()
    )
    .withColumn(
        "flag_missing_dropoff_timestamp",
        F.col("tpep_dropoff_datetime").isNull()
    )
    .withColumn(
        "flag_non_positive_duration",
        F.coalesce(
            F.col("trip_duration_seconds") <= 0,
            F.lit(False)
        )
    )
    .withColumn(
        "flag_duration_over_24h",
        F.coalesce(
            F.col("trip_duration_seconds") > 86400,
            F.lit(False)
        )
    )
    .withColumn(
        "flag_zero_distance",
        F.coalesce(
            F.col("trip_distance") == 0,
            F.lit(False)
        )
    )
    .withColumn(
        "flag_distance_over_100_miles",
        F.coalesce(
            F.col("trip_distance") > 100,
            F.lit(False)
        )
    )
    .withColumn(
        "flag_negative_fare",
        F.coalesce(
            F.col("fare_amount") < 0,
            F.lit(False)
        )
    )
    .withColumn(
        "flag_negative_tip",
        F.coalesce(
            F.col("tip_amount") < 0,
            F.lit(False)
        )
    )
    .withColumn(
        "flag_negative_total",
        F.coalesce(
            F.col("total_amount") < 0,
            F.lit(False)
        )
    )
    .withColumn(
        "flag_missing_passenger_count",
        F.col("passenger_count").isNull()
    )
    .withColumn(
        "flag_non_positive_passenger_count",
        F.coalesce(
            F.col("passenger_count") <= 0,
            F.lit(False)
        )
    )
    .withColumn(
        "flag_invalid_pickup_zone",
        F.col("PULocationID").isNull() |
        (F.col("PULocationID") <= 0)
    )
    .withColumn(
        "flag_invalid_dropoff_zone",
        F.col("DOLocationID").isNull() |
        (F.col("DOLocationID") <= 0)
    )
)


# --------------------------------------------------
# 6. SUMMARISE DATA QUALITY FLAGS
# --------------------------------------------------

print("\nDATA QUALITY FLAG SUMMARY")
print("--------------------------")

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

summary_expressions = [
    F.sum(
        F.when(F.col(column), 1).otherwise(0)
    ).alias(column)
    for column in flag_columns
]

df.agg(*summary_expressions).show(
    truncate=False,
    vertical=True
)


# --------------------------------------------------
# 7. INSPECT FLAGGED RECORDS
# --------------------------------------------------

print("\nSAMPLE FLAGGED RECORDS")
print("----------------------")

flag_condition = F.lit(False)

for column in flag_columns:
    flag_condition = flag_condition | F.col(column)

df.filter(flag_condition).select(
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_duration_seconds",
    "trip_distance",
    "passenger_count",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "PULocationID",
    "DOLocationID"
).show(10, truncate=False)


# --------------------------------------------------
# 8. SAVE FLAGGED DATASET
# --------------------------------------------------

print("\nSaving dataset with quality flags...")

df.write \
    .mode("overwrite") \
    .parquet(str(OUTPUT_PATH))

print("Dataset saved successfully.")
print("Output location:", OUTPUT_PATH)


# --------------------------------------------------
# 9. VERIFY SAVED DATASET
# --------------------------------------------------

print("\nVERIFYING SAVED DATASET")
print("-----------------------")

saved_df = spark.read.parquet(str(OUTPUT_PATH))

original_count = df.count()
saved_count = saved_df.count()

print("Records before saving:", original_count)
print("Records after saving:", saved_count)

if original_count == saved_count:
    print("\nVALIDATION PASSED")
else:
    print("\nVALIDATION FAILED")


print("\n========== QUALITY FLAGGING COMPLETE ==========")

spark.stop()
