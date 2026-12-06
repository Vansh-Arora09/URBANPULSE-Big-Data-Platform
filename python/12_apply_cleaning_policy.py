
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ============================================================
# URBANPULSE
# PHASE 2: APPLY MISSING-VALUE AND OUTLIER TREATMENT POLICY
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "dataset" / "processed" / "september_quality_flags.parquet"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"


spark = (
    SparkSession.builder
    .appName("URBANPULSE_Phase2_CleaningPolicy")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("\n========== URBANPULSE ==========")
print("PHASE 2: APPLYING CLEANING POLICY")
print("================================\n")


# ------------------------------------------------------------
# 1. LOAD THE EXISTING SEPTEMBER DATASET
# ------------------------------------------------------------

df = spark.read.parquet(str(INPUT_PATH))

total_records = df.count()

print("1. INPUT DATASET")
print("----------------")
print(f"Total records: {total_records}")


# ------------------------------------------------------------
# 2. CALCULATE TRIP DURATION AND AVERAGE SPEED
# ------------------------------------------------------------

df = df.withColumn(
    "trip_duration_seconds",
    F.timestamp_diff(
        "SECOND",
        F.col("tpep_pickup_datetime"),
        F.col("tpep_dropoff_datetime")
    )
)

df = df.withColumn(
    "average_speed_mph",
    F.when(
        (F.col("trip_duration_seconds") > 0) &
        F.col("trip_distance").isNotNull(),
        F.col("trip_distance") /
        (F.col("trip_duration_seconds") / 3600.0)
    )
)


# ------------------------------------------------------------
# 3. ADD ADDITIONAL OUTLIER FLAGS
# ------------------------------------------------------------

# Average speed above 100 mph
df = df.withColumn(
    "flag_speed_over_100_mph",
    F.when(
        F.col("average_speed_mph") > 100,
        1
    ).otherwise(0)
)

# Extremely large distance above 500 miles
df = df.withColumn(
    "flag_distance_over_500_miles",
    F.when(
        F.col("trip_distance") > 500,
        1
    ).otherwise(0)
)

# Suspiciously high fare for a very short trip
df = df.withColumn(
    "flag_suspicious_high_fare_short_trip",
    F.when(
        (F.col("fare_amount") > 500) &
        (F.col("trip_distance") <= 10) &
        (F.col("trip_duration_seconds") <= 600),
        1
    ).otherwise(0)
)


# ------------------------------------------------------------
# 4. MISSING-VALUE TREATMENT
# ------------------------------------------------------------

# No blanket imputation is performed.
# Original NULL values are preserved.
#
# passenger_count, RatecodeID, store_and_fwd_flag,
# surcharge fields and request_source remain unchanged.


print("\n2. MISSING-VALUE POLICY")
print("-----------------------")
print("Original NULL values are preserved.")
print("No zero or median imputation has been applied.")


# ------------------------------------------------------------
# 5. REPORT ADDITIONAL OUTLIER FLAGS
# ------------------------------------------------------------

print("\n3. ADDITIONAL OUTLIER FLAGS")
print("---------------------------")

flag_columns = [
    "flag_speed_over_100_mph",
    "flag_distance_over_500_miles",
    "flag_suspicious_high_fare_short_trip"
]

for column in flag_columns:
    count = df.filter(F.col(column) == 1).count()
    print(f"{column}: {count}")


# ------------------------------------------------------------
# 6. CREATE ANALYSIS-SPECIFIC DATASETS
# ------------------------------------------------------------

# A. PICKUP DEMAND
# Retain records with a valid pickup timestamp and pickup zone.
# Other unusual trip values do not automatically remove demand.

pickup_demand = df.filter(
    F.col("tpep_pickup_datetime").isNotNull() &
    F.col("PULocationID").isNotNull() &
    (F.col("PULocationID") > 0)
)


# B. TRIP DURATION
# Retain only positive durations up to 24 hours.

trip_duration = df.filter(
    F.col("tpep_pickup_datetime").isNotNull() &
    F.col("tpep_dropoff_datetime").isNotNull() &
    (F.col("trip_duration_seconds") > 0) &
    (F.col("trip_duration_seconds") <= 86400)
)


# C. REVENUE ANALYSIS
# Exclude negative fare/total records and the specifically
# flagged high-fare, very-short-trip combinations.
# Negative tips are preserved and remain separately flagged.

revenue_analysis = df.filter(
    F.col("fare_amount").isNotNull() &
    F.col("total_amount").isNotNull() &
    (F.col("fare_amount") >= 0) &
    (F.col("total_amount") >= 0) &
    (F.col("flag_suspicious_high_fare_short_trip") == 0)
)


# D. DISTANCE ANALYSIS
# Require a positive distance, valid trip duration,
# and average speed at or below 100 mph.
# Long-distance trips with plausible speeds are retained.

distance_analysis = df.filter(
    F.col("trip_distance").isNotNull() &
    (F.col("trip_distance") > 0) &
    (F.col("trip_duration_seconds") > 0) &
    (F.col("trip_duration_seconds") <= 86400) &
    (F.col("average_speed_mph") <= 100)
)


# ------------------------------------------------------------
# 7. SAVE THE CLEANED DATASETS
# ------------------------------------------------------------

datasets = {
    "september_cleaned_master.parquet": df,
    "pickup_demand_final.parquet": pickup_demand,
    "trip_duration_final.parquet": trip_duration,
    "revenue_analysis_final.parquet": revenue_analysis,
    "distance_analysis_final.parquet": distance_analysis
}

print("\n4. SAVING CLEANED DATASETS")
print("--------------------------")

for filename, dataset in datasets.items():

    output_path = OUTPUT_DIR / filename

    dataset.write.mode("errorifexists").parquet(
        str(output_path)
    )

    print(f"Saved: {filename}")


# ------------------------------------------------------------
# 8. RECORD COUNT SUMMARY
# ------------------------------------------------------------

print("\n5. FINAL DATASET RECORD COUNTS")
print("------------------------------")

for filename, dataset in datasets.items():
    print(f"{filename}: {dataset.count()}")


# ------------------------------------------------------------
# 9. CLEANING POLICY SUMMARY
# ------------------------------------------------------------

print("\n6. CLEANING POLICY SUMMARY")
print("--------------------------")

print("Original September records:", total_records)
print("NULL values: preserved")
print("Original monetary values: preserved in master dataset")
print("Zero-duration trips: excluded from duration analysis")
print("Trips over 24 hours: excluded from duration analysis")
print("Speed above 100 mph: excluded from distance analysis")
print("Suspicious short-trip high fares: excluded from revenue analysis")
print("Unusual long-distance trips with plausible speed: retained")

print("\n================================")
print("CLEANING POLICY APPLICATION COMPLETED")
print("================================\n")

spark.stop()
