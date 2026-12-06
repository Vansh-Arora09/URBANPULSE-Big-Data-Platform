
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

PROCESSED_DIR = PROJECT_DIR / "dataset" / "processed"


# --------------------------------------------------
# 2. START SPARK
# --------------------------------------------------

spark = (
    SparkSession.builder
    .appName("URBANPULSE - Analysis Dataset Preparation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# --------------------------------------------------
# 3. LOAD QUALITY-FLAGGED DATA
# --------------------------------------------------

print("\n========== URBANPULSE ==========")
print("PHASE 2: ANALYSIS DATASET CREATION")
print("================================")

df = spark.read.parquet(str(INPUT_PATH))

total_records = df.count()

print("\nSource dataset records:", total_records)


# --------------------------------------------------
# 4. DEFINE ANALYSIS CONDITIONS
# --------------------------------------------------

# Pickup demand:
# Keep records with a valid pickup timestamp and pickup zone.

demand_condition = (
    F.col("tpep_pickup_datetime").isNotNull()
    & F.col("PULocationID").isNotNull()
    & (F.col("PULocationID") > 0)
)


# Trip duration:
# Keep trips with a duration greater than zero
# and no longer than 24 hours.

duration_condition = (
    F.col("tpep_pickup_datetime").isNotNull()
    & F.col("tpep_dropoff_datetime").isNotNull()
    & (F.col("trip_duration_seconds") > 0)
    & (F.col("trip_duration_seconds") <= 86400)
)


# Revenue:
# Keep records with non-negative fare and total amounts.

revenue_condition = (
    F.col("fare_amount").isNotNull()
    & F.col("total_amount").isNotNull()
    & (F.col("fare_amount") >= 0)
    & (F.col("total_amount") >= 0)
)


# --------------------------------------------------
# 5. CREATE THREE ANALYSIS DATASETS
# --------------------------------------------------

demand_df = df.filter(demand_condition)

duration_df = df.filter(duration_condition)

revenue_df = df.filter(revenue_condition)


# --------------------------------------------------
# 6. SAVE DATASETS
# --------------------------------------------------

datasets = [
    (
        "PICKUP DEMAND",
        demand_df,
        PROCESSED_DIR / "pickup_demand.parquet",
        3876022
    ),
    (
        "TRIP DURATION",
        duration_df,
        PROCESSED_DIR / "trip_duration.parquet",
        3827802
    ),
    (
        "REVENUE ANALYSIS",
        revenue_df,
        PROCESSED_DIR / "revenue_analysis.parquet",
        3861311
    )
]


all_valid = True

for name, dataset, output_path, expected_count in datasets:

    print("\n--------------------------------")
    print(name, "DATASET")
    print("--------------------------------")

    print("Saving dataset...")

    dataset.write \
        .mode("overwrite") \
        .parquet(str(output_path))

    print("Saved at:", output_path)

    # Read the saved dataset again for verification
    saved_df = spark.read.parquet(str(output_path))

    saved_count = saved_df.count()

    print("Expected records:", expected_count)
    print("Saved records:", saved_count)

    if saved_count == expected_count:
        print("Dataset validation: PASSED")
    else:
        print("Dataset validation: FAILED")
        all_valid = False


# --------------------------------------------------
# 7. FINAL VALIDATION
# --------------------------------------------------

print("\n========== FINAL VALIDATION ==========")

print("Original source records:", total_records)

if all_valid:
    print("ALL THREE DATASETS VALIDATED SUCCESSFULLY")
else:
    print("VALIDATION FAILED - PLEASE CHECK THE OUTPUT")

print("\n========== PHASE 2 - STEP 5 COMPLETE ==========")

spark.stop()
