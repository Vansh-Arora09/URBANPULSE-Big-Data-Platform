from pyspark.sql import functions as F
from pyspark.sql import SparkSession
import os

# ============================================
# URBANPULSE
# PHASE 3: FINAL FEATURE DATASET PREPARATION
# ============================================

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Final_Feature_Preparation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

BASE_PATH = "dataset/processed"
OUTPUT_PATH = os.path.join(BASE_PATH, "final_features")

os.makedirs(OUTPUT_PATH, exist_ok=True)

# --------------------------------------------
# 1. Read the validated feature datasets
# --------------------------------------------

pickup_path = os.path.join(
    BASE_PATH,
    "pickup_demand_location_features.parquet"
)

trip_path = os.path.join(
    BASE_PATH,
    "trip_location_features.parquet"
)

pickup_df = spark.read.parquet(pickup_path)
trip_df = spark.read.parquet(trip_path)

print("\n========== URBANPULSE ==========")
print("PHASE 3: FINAL FEATURE PREPARATION")
print("================================")

# --------------------------------------------
# 2. Define required engineered features
# --------------------------------------------

pickup_required = [
    "pickup_date",
    "pickup_hour",
    "pickup_day",
    "pickup_month",
    "pickup_year",
    "pickup_day_of_week",
    "pickup_day_name",
    "is_weekend",
    "pickup_time_period",
    "is_peak_period",
    "pickup_zone",
    "pickup_borough",
    "pickup_service_zone",
    "dropoff_zone",
    "dropoff_borough",
    "dropoff_service_zone"
]

trip_required = [
    "trip_duration_seconds",
    "trip_duration_minutes",
    "average_speed_mph",
    "distance_category",
    "duration_category",
    "flag_speed_over_100_mph",
    "pickup_zone",
    "pickup_borough",
    "pickup_service_zone",
    "dropoff_zone",
    "dropoff_borough",
    "dropoff_service_zone"
]

# --------------------------------------------
# 3. Check required columns
# --------------------------------------------

pickup_missing_columns = [
    c for c in pickup_required
    if c not in pickup_df.columns
]

trip_missing_columns = [
    c for c in trip_required
    if c not in trip_df.columns
]

print("\n1. REQUIRED FEATURE CHECK")
print("-------------------------")

print("Missing pickup features:", pickup_missing_columns)
print("Missing trip features:", trip_missing_columns)

if pickup_missing_columns or trip_missing_columns:
    raise ValueError(
        "Required features are missing. "
        "Final datasets cannot be prepared."
    )

print("[PASS] All required features are available")

# --------------------------------------------
# 4. Check engineered feature NULL values
# --------------------------------------------

print("\n2. ENGINEERED FEATURE NULL CHECK")
print("--------------------------------")

pickup_null_columns = [
    "pickup_date",
    "pickup_hour",
    "pickup_day",
    "pickup_month",
    "pickup_year",
    "pickup_day_of_week",
    "pickup_day_name",
    "is_weekend",
    "pickup_time_period",
    "is_peak_period",
    "pickup_zone",
    "pickup_borough",
    "pickup_service_zone",
    "dropoff_zone",
    "dropoff_borough",
    "dropoff_service_zone"
]

trip_null_columns = [
    "trip_duration_seconds",
    "trip_duration_minutes",
    "average_speed_mph",
    "distance_category",
    "duration_category",
    "pickup_zone",
    "pickup_borough",
    "pickup_service_zone",
    "dropoff_zone",
    "dropoff_borough",
    "dropoff_service_zone"
]

def count_feature_nulls(df, columns):

    result = df.agg(
        *[
            F.sum(
                F.when(F.col(column).isNull(), 1).otherwise(0)
            ).alias(column)
            for column in columns
        ]
    ).first()

    return result.asDict()

pickup_nulls = count_feature_nulls(
    pickup_df,
    pickup_null_columns
)

trip_nulls = count_feature_nulls(
    trip_df,
    trip_null_columns
)

for column, count in pickup_nulls.items():
    if count > 0:
        print(f"Pickup NULL: {column} = {count}")

for column, count in trip_nulls.items():
    if count > 0:
        print(f"Trip NULL: {column} = {count}")

pickup_nulls_valid = all(
    count == 0 for count in pickup_nulls.values()
)

trip_nulls_valid = all(
    count == 0 for count in trip_nulls.values()
)

print(
    "[PASS] Pickup engineered features contain no NULL values"
    if pickup_nulls_valid
    else "[FAIL] Pickup engineered features contain NULL values"
)

print(
    "[PASS] Trip engineered features contain no NULL values"
    if trip_nulls_valid
    else "[FAIL] Trip engineered features contain NULL values"
)

if not pickup_nulls_valid or not trip_nulls_valid:
    raise ValueError(
        "Unexpected NULL values in required engineered features."
    )

# --------------------------------------------
# 5. Prepare final datasets
# --------------------------------------------

print("\n3. FINAL DATASET PREPARATION")
print("----------------------------")

pickup_output = os.path.join(
    OUTPUT_PATH,
    "pickup_demand_final_features.parquet"
)

trip_output = os.path.join(
    OUTPUT_PATH,
    "trip_analysis_final_features.parquet"
)

pickup_count = pickup_df.count()
trip_count = trip_df.count()

pickup_df.write.mode("errorifexists").parquet(
    pickup_output
)

trip_df.write.mode("errorifexists").parquet(
    trip_output
)

print("Pickup feature dataset saved")
print("Trip feature dataset saved")

# --------------------------------------------
# 6. Read back and verify saved datasets
# --------------------------------------------

print("\n4. SAVED DATASET VALIDATION")
print("---------------------------")

pickup_saved = spark.read.parquet(pickup_output)
trip_saved = spark.read.parquet(trip_output)

pickup_saved_count = pickup_saved.count()
trip_saved_count = trip_saved.count()

print("Pickup source records:", pickup_count)
print("Pickup saved records:", pickup_saved_count)

print("Trip source records:", trip_count)
print("Trip saved records:", trip_saved_count)

pickup_valid = pickup_count == pickup_saved_count
trip_valid = trip_count == trip_saved_count

print(
    "[PASS] Pickup dataset record count preserved"
    if pickup_valid
    else "[FAIL] Pickup dataset record count mismatch"
)

print(
    "[PASS] Trip dataset record count preserved"
    if trip_valid
    else "[FAIL] Trip dataset record count mismatch"
)

# --------------------------------------------
# 7. Display final dataset information
# --------------------------------------------

print("\n5. FINAL DATASET INFORMATION")
print("----------------------------")

print("\nPICKUP DEMAND FINAL FEATURES")
print("Columns:", len(pickup_saved.columns))
print("Records:", pickup_saved_count)
pickup_saved.printSchema()

print("\nTRIP ANALYSIS FINAL FEATURES")
print("Columns:", len(trip_saved.columns))
print("Records:", trip_saved_count)
trip_saved.printSchema()

# --------------------------------------------
# 8. Final summary
# --------------------------------------------

print("\n========================================")
print("PHASE 3 FINAL PREPARATION SUMMARY")
print("========================================")

checks = [
    pickup_nulls_valid,
    trip_nulls_valid,
    pickup_valid,
    trip_valid
]

passed = sum(checks)
failed = len(checks) - passed

print("Total checks:", len(checks))
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nPHASE 3 FINAL FEATURE DATASETS READY")
else:
    print("\nPHASE 3 FINAL PREPARATION FAILED")

print("========================================")

spark.stop()
