
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "dataset" / "processed"


# --------------------------------------------------
# 2. START SPARK
# --------------------------------------------------

spark = (
    SparkSession.builder
    .appName("URBANPULSE - Final Preprocessing Validation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# --------------------------------------------------
# 3. LOAD THE THREE DATASETS
# --------------------------------------------------

print("\n========== URBANPULSE ==========")
print("PHASE 2: FINAL PREPROCESSING VALIDATION")
print("================================")

demand_df = spark.read.parquet(
    str(PROCESSED_DIR / "pickup_demand.parquet")
)

duration_df = spark.read.parquet(
    str(PROCESSED_DIR / "trip_duration.parquet")
)

revenue_df = spark.read.parquet(
    str(PROCESSED_DIR / "revenue_analysis.parquet")
)


# --------------------------------------------------
# 4. CHECK QUALITY FLAG PRESERVATION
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

datasets = [
    ("PICKUP DEMAND", demand_df),
    ("TRIP DURATION", duration_df),
    ("REVENUE ANALYSIS", revenue_df)
]

all_passed = True


print("\nQUALITY FLAG PRESERVATION")
print("-------------------------")

for name, dataset in datasets:

    missing_flags = [
        column for column in flag_columns
        if column not in dataset.columns
    ]

    if len(missing_flags) == 0:
        print(name + ": ALL FLAGS PRESENT")
    else:
        print(name + ": MISSING FLAGS", missing_flags)
        all_passed = False


# --------------------------------------------------
# 5. CHECK PICKUP DEMAND DATASET
# --------------------------------------------------

print("\nPICKUP DEMAND VALIDATION")
print("------------------------")

demand_violations = demand_df.filter(
    F.col("tpep_pickup_datetime").isNull()
    | F.col("PULocationID").isNull()
    | (F.col("PULocationID") <= 0)
).count()

print("Invalid demand records:", demand_violations)

if demand_violations == 0:
    print("PICKUP DEMAND: PASSED")
else:
    print("PICKUP DEMAND: FAILED")
    all_passed = False


# --------------------------------------------------
# 6. CHECK TRIP DURATION DATASET
# --------------------------------------------------

print("\nTRIP DURATION VALIDATION")
print("------------------------")

duration_violations = duration_df.filter(
    F.col("tpep_pickup_datetime").isNull()
    | F.col("tpep_dropoff_datetime").isNull()
    | (F.col("trip_duration_seconds") <= 0)
    | (F.col("trip_duration_seconds") > 86400)
).count()

print("Invalid duration records:", duration_violations)

if duration_violations == 0:
    print("TRIP DURATION: PASSED")
else:
    print("TRIP DURATION: FAILED")
    all_passed = False


# --------------------------------------------------
# 7. CHECK REVENUE DATASET
# --------------------------------------------------

print("\nREVENUE VALIDATION")
print("------------------")

revenue_violations = revenue_df.filter(
    F.col("fare_amount").isNull()
    | F.col("total_amount").isNull()
    | (F.col("fare_amount") < 0)
    | (F.col("total_amount") < 0)
).count()

print("Invalid revenue records:", revenue_violations)

if revenue_violations == 0:
    print("REVENUE ANALYSIS: PASSED")
else:
    print("REVENUE ANALYSIS: FAILED")
    all_passed = False


# --------------------------------------------------
# 8. CHECK SEPTEMBER PICKUP DATES
# --------------------------------------------------

print("\nSEPTEMBER DATE VALIDATION")
print("-------------------------")

for name, dataset in datasets:

    outside_september = dataset.filter(
        (F.year("tpep_pickup_datetime") != 2026)
        | (F.month("tpep_pickup_datetime") != 9)
    ).count()

    print(name, "- Outside September:", outside_september)

    if outside_september != 0:
        all_passed = False


# --------------------------------------------------
# 9. FINAL RESULT
# --------------------------------------------------

print("\n========== FINAL RESULT ==========")

if all_passed:
    print("ALL PREPROCESSING VALIDATIONS PASSED")
else:
    print("SOME VALIDATIONS FAILED - REVIEW THE OUTPUT")

print("\n========== VALIDATION COMPLETE ==========")

spark.stop()
