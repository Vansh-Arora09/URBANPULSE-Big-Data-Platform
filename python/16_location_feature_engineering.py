
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pathlib import Path
import os


# ============================================================
# URBANPULSE
# PHASE 3: LOCATION-BASED FEATURE ENGINEERING
# ============================================================

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Location_Feature_Engineering")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# ------------------------------------------------------------
# 1. DEFINE FILE PATHS
# ------------------------------------------------------------

lookup_path = "dataset/raw/taxi_zone_lookup.csv"

demand_path = "dataset/processed/pickup_demand_features.parquet"
trip_path = "dataset/processed/trip_features.parquet"

demand_output = (
    "dataset/processed/pickup_demand_location_features.parquet"
)

trip_output = (
    "dataset/processed/trip_location_features.parquet"
)

print("\n========== URBANPULSE ==========")
print("PHASE 3: LOCATION-BASED FEATURE ENGINEERING")
print("================================\n")


# ------------------------------------------------------------
# 2. READ THE TAXI ZONE LOOKUP
# ------------------------------------------------------------

zone_lookup = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .option("mode", "FAILFAST")
    .csv(lookup_path)
)

# Standardise the reference columns.
zone_lookup = zone_lookup.select(
    F.col("LocationID").cast("integer").alias("LocationID"),
    F.trim(F.col("Borough")).alias("Borough"),
    F.trim(F.col("Zone")).alias("Zone"),
    F.trim(F.col("service_zone")).alias("service_zone")
)

print("1. REFERENCE DATASET VALIDATION")
print("--------------------------------")

lookup_count = zone_lookup.count()
distinct_ids = zone_lookup.select("LocationID").distinct().count()

duplicate_ids = (
    zone_lookup.groupBy("LocationID")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

null_location_ids = zone_lookup.filter(
    F.col("LocationID").isNull()
).count()

null_zone_names = zone_lookup.filter(
    F.col("Zone").isNull()
).count()

print("Total lookup records:", lookup_count)
print("Distinct Location IDs:", distinct_ids)
print("Duplicate Location IDs:", duplicate_ids)
print("Null Location IDs:", null_location_ids)
print("Null Zone Names:", null_zone_names)

if duplicate_ids > 0:
    raise ValueError(
        "Duplicate LocationIDs found. Stop before joining."
    )

if null_location_ids > 0 or null_zone_names > 0:
    raise ValueError(
        "Invalid reference records found. Review the lookup file."
    )

print("\nReference dataset validation passed.")


# ------------------------------------------------------------
# 3. FUNCTION TO ADD PICKUP AND DROPOFF LOCATION FEATURES
# ------------------------------------------------------------

def add_location_features(input_df):

    # Prepare pickup-zone mapping.
    pickup_lookup = F.broadcast(
        zone_lookup.select(
            F.col("LocationID").alias("pickup_lookup_id"),
            F.col("Borough").alias("pickup_borough"),
            F.col("Zone").alias("pickup_zone"),
            F.col("service_zone").alias("pickup_service_zone")
        )
    )

    # Prepare drop-off-zone mapping.
    dropoff_lookup = F.broadcast(
        zone_lookup.select(
            F.col("LocationID").alias("dropoff_lookup_id"),
            F.col("Borough").alias("dropoff_borough"),
            F.col("Zone").alias("dropoff_zone"),
            F.col("service_zone").alias("dropoff_service_zone")
        )
    )

    # Join pickup LocationID with the reference dataset.
    result = (
        input_df
        .join(
            pickup_lookup,
            input_df["PULocationID"]
            == pickup_lookup["pickup_lookup_id"],
            "left"
        )
        .drop("pickup_lookup_id")
    )

    # Join drop-off LocationID with the reference dataset.
    result = (
        result
        .join(
            dropoff_lookup,
            result["DOLocationID"]
            == dropoff_lookup["dropoff_lookup_id"],
            "left"
        )
        .drop("dropoff_lookup_id")
    )

    return result


# ------------------------------------------------------------
# 4. CHECK OUTPUT PATHS
# ------------------------------------------------------------

if os.path.exists(demand_output):
    raise FileExistsError(
        f"Output already exists: {demand_output}"
    )

if os.path.exists(trip_output):
    raise FileExistsError(
        f"Output already exists: {trip_output}"
    )


# ------------------------------------------------------------
# 5. ENRICH PICKUP DEMAND DATASET
# ------------------------------------------------------------

print("\n2. PICKUP DEMAND LOCATION FEATURES")
print("----------------------------------")

demand_df = spark.read.parquet(demand_path)

demand_input_count = demand_df.count()

demand_location_df = add_location_features(demand_df)

demand_output_count = demand_location_df.count()

unmatched_pickups = demand_location_df.filter(
    F.col("pickup_zone").isNull()
).count()

unmatched_dropoffs = demand_location_df.filter(
    F.col("dropoff_zone").isNull()
).count()

print("Input records:", demand_input_count)
print("Output records:", demand_output_count)
print("Unmatched pickup locations:", unmatched_pickups)
print("Unmatched drop-off locations:", unmatched_dropoffs)
print("Total columns:", len(demand_location_df.columns))

demand_location_df.select(
    "PULocationID",
    "pickup_zone",
    "pickup_borough",
    "DOLocationID",
    "dropoff_zone",
    "dropoff_borough"
).show(10, truncate=False)

if demand_input_count != demand_output_count:
    raise ValueError(
        "Pickup demand record count changed after joining."
    )

demand_location_df.write.mode("errorifexists").parquet(
    demand_output
)

print("Saved:", demand_output)


# ------------------------------------------------------------
# 6. ENRICH TRIP FEATURE DATASET
# ------------------------------------------------------------

print("\n3. TRIP LOCATION FEATURES")
print("-------------------------")

trip_df = spark.read.parquet(trip_path)

trip_input_count = trip_df.count()

trip_location_df = add_location_features(trip_df)

trip_output_count = trip_location_df.count()

trip_unmatched_pickups = trip_location_df.filter(
    F.col("pickup_zone").isNull()
).count()

trip_unmatched_dropoffs = trip_location_df.filter(
    F.col("dropoff_zone").isNull()
).count()

print("Input records:", trip_input_count)
print("Output records:", trip_output_count)
print("Unmatched pickup locations:", trip_unmatched_pickups)
print("Unmatched drop-off locations:", trip_unmatched_dropoffs)
print("Total columns:", len(trip_location_df.columns))

trip_location_df.select(
    "PULocationID",
    "pickup_zone",
    "pickup_borough",
    "DOLocationID",
    "dropoff_zone",
    "dropoff_borough"
).show(10, truncate=False)

if trip_input_count != trip_output_count:
    raise ValueError(
        "Trip record count changed after joining."
    )

trip_location_df.write.mode("errorifexists").parquet(
    trip_output
)

print("Saved:", trip_output)


# ------------------------------------------------------------
# 7. FINAL SUMMARY
# ------------------------------------------------------------

print("\n4. LOCATION FEATURE ENGINEERING SUMMARY")
print("----------------------------------------")

print("Reference lookup records:", lookup_count)

print(
    "Pickup demand records:",
    demand_output_count
)

print(
    "Trip feature records:",
    trip_output_count
)

print("\nNew location features:")
print("- pickup_zone")
print("- pickup_borough")
print("- pickup_service_zone")
print("- dropoff_zone")
print("- dropoff_borough")
print("- dropoff_service_zone")

print("\n========================================")
print("LOCATION FEATURE ENGINEERING COMPLETED")
print("========================================")

spark.stop()
