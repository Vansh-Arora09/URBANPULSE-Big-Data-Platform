
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ============================================================
# URBANPULSE
# PHASE 2: FINAL CLEANING VALIDATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "processed"

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Final_Cleaning_Validation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("\n========== URBANPULSE ==========")
print("PHASE 2: FINAL CLEANING VALIDATION")
print("=================================\n")


# ------------------------------------------------------------
# 1. LOAD ORIGINAL AND FINAL DATASETS
# ------------------------------------------------------------

original = spark.read.parquet(
    str(DATA_DIR / "september_quality_flags.parquet")
)

master = spark.read.parquet(
    str(DATA_DIR / "september_cleaned_master.parquet")
)

demand = spark.read.parquet(
    str(DATA_DIR / "pickup_demand_final.parquet")
)

duration = spark.read.parquet(
    str(DATA_DIR / "trip_duration_final.parquet")
)

revenue = spark.read.parquet(
    str(DATA_DIR / "revenue_analysis_final.parquet")
)

distance = spark.read.parquet(
    str(DATA_DIR / "distance_analysis_final.parquet")
)


# ------------------------------------------------------------
# 2. VERIFY RECORD COUNTS
# ------------------------------------------------------------

print("1. RECORD COUNT VALIDATION")
print("--------------------------")

datasets = {
    "Original September": original,
    "Cleaned master": master,
    "Pickup demand": demand,
    "Trip duration": duration,
    "Revenue analysis": revenue,
    "Distance analysis": distance
}

counts = {}

for name, dataset in datasets.items():
    counts[name] = dataset.count()
    print(f"{name}: {counts[name]}")


# ------------------------------------------------------------
# 3. VERIFY NULL VALUE PRESERVATION
# ------------------------------------------------------------

print("\n2. NULL VALUE PRESERVATION")
print("--------------------------")

columns_to_check = [
    "passenger_count",
    "RatecodeID",
    "store_and_fwd_flag",
    "congestion_surcharge",
    "Airport_fee",
    "request_source"
]

null_validation = True

for column in columns_to_check:

    original_nulls = original.filter(
        F.col(column).isNull()
    ).count()

    master_nulls = master.filter(
        F.col(column).isNull()
    ).count()

    passed = original_nulls == master_nulls

    print(
        f"{column}: original={original_nulls}, "
        f"master={master_nulls}, "
        f"PASS={passed}"
    )

    if not passed:
        null_validation = False


# ------------------------------------------------------------
# 4. VERIFY PICKUP DEMAND DATASET
# ------------------------------------------------------------

print("\n3. PICKUP DEMAND VALIDATION")
print("---------------------------")

invalid_demand = demand.filter(
    F.col("tpep_pickup_datetime").isNull() |
    F.col("PULocationID").isNull() |
    (F.col("PULocationID") <= 0)
).count()

print("Invalid demand records:", invalid_demand)


# ------------------------------------------------------------
# 5. VERIFY TRIP DURATION DATASET
# ------------------------------------------------------------

print("\n4. TRIP DURATION VALIDATION")
print("---------------------------")

invalid_duration = duration.filter(
    F.col("tpep_pickup_datetime").isNull() |
    F.col("tpep_dropoff_datetime").isNull() |
    (F.col("trip_duration_seconds") <= 0) |
    (F.col("trip_duration_seconds") > 86400)
).count()

print("Invalid duration records:", invalid_duration)


# ------------------------------------------------------------
# 6. VERIFY REVENUE DATASET
# ------------------------------------------------------------

print("\n5. REVENUE DATASET VALIDATION")
print("-----------------------------")

invalid_revenue = revenue.filter(
    F.col("fare_amount").isNull() |
    F.col("total_amount").isNull() |
    (F.col("fare_amount") < 0) |
    (F.col("total_amount") < 0) |
    (F.col("flag_suspicious_high_fare_short_trip") == 1)
).count()

print("Invalid revenue records:", invalid_revenue)


# ------------------------------------------------------------
# 7. VERIFY DISTANCE DATASET
# ------------------------------------------------------------

print("\n6. DISTANCE DATASET VALIDATION")
print("------------------------------")

invalid_distance = distance.filter(
    F.col("trip_distance").isNull() |
    (F.col("trip_distance") <= 0) |
    (F.col("trip_duration_seconds") <= 0) |
    (F.col("trip_duration_seconds") > 86400) |
    F.col("average_speed_mph").isNull() |
    (F.col("average_speed_mph") > 100)
).count()

print("Invalid distance records:", invalid_distance)


# ------------------------------------------------------------
# 8. VERIFY OUTLIER FLAGS
# ------------------------------------------------------------

print("\n7. OUTLIER FLAG VALIDATION")
print("--------------------------")

flag_columns = [
    "flag_speed_over_100_mph",
    "flag_distance_over_500_miles",
    "flag_suspicious_high_fare_short_trip"
]

for column in flag_columns:

    flagged_count = master.filter(
        F.col(column) == 1
    ).count()

    print(f"{column}: {flagged_count}")


# ------------------------------------------------------------
# 9. VERIFY SEPTEMBER DATE RANGE
# ------------------------------------------------------------

print("\n8. SEPTEMBER DATE VALIDATION")
print("----------------------------")

outside_september = master.filter(
    (F.col("tpep_pickup_datetime") <
     F.lit("2026-09-01 00:00:00")) |
    (F.col("tpep_pickup_datetime") >=
     F.lit("2026-10-01 00:00:00")) |
    F.col("tpep_pickup_datetime").isNull()
).count()

print("Records outside September:", outside_september)


# ------------------------------------------------------------
# 10. FINAL VALIDATION RESULT
# ------------------------------------------------------------

print("\n9. FINAL VALIDATION RESULT")
print("--------------------------")

checks = {
    "Master record count preserved":
        counts["Original September"] == counts["Cleaned master"],

    "Pickup demand record count":
        counts["Pickup demand"] == counts["Cleaned master"],

    "NULL values preserved":
        null_validation,

    "Pickup demand rules":
        invalid_demand == 0,

    "Trip duration rules":
        invalid_duration == 0,

    "Revenue rules":
        invalid_revenue == 0,

    "Distance rules":
        invalid_distance == 0,

    "September date range":
        outside_september == 0
}

all_passed = True

for check_name, passed in checks.items():
    print(f"{check_name}: {'PASS' if passed else 'FAIL'}")

    if not passed:
        all_passed = False


print("\n=================================")

if all_passed:
    print("ALL FINAL CLEANING VALIDATIONS PASSED")
else:
    print("VALIDATION FAILED - REVIEW THE RESULTS")

print("=================================\n")

spark.stop()
