
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = PROJECT_DIR / "dataset" / "raw" / "yellow_tripdata_2026-09.parquet"

OUTPUT_PATH = PROJECT_DIR / "dataset" / "processed" / "september_cohort.parquet"


# --------------------------------------------------
# 2. START SPARK
# --------------------------------------------------

spark = (
    SparkSession.builder
    .appName("URBANPULSE - September Cohort Preparation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# --------------------------------------------------
# 3. LOAD RAW DATA
# --------------------------------------------------

print("\n========== URBANPULSE ==========")
print("PHASE 2: DATA PREPROCESSING")
print("================================")

print("\nLoading original dataset...")

df = spark.read.parquet(str(INPUT_PATH))

print("Original record count:", df.count())


# --------------------------------------------------
# 4. CREATE SEPTEMBER 2026 COHORT
# --------------------------------------------------

print("\nCreating September 2026 study cohort...")

september_df = df.filter(
    (F.col("tpep_pickup_datetime") >= F.lit("2026-09-01 00:00:00")) &
    (F.col("tpep_pickup_datetime") < F.lit("2026-10-01 00:00:00"))
)

september_count = september_df.count()

print("September cohort records:", september_count)


# --------------------------------------------------
# 5. VALIDATE THE COHORT
# --------------------------------------------------

print("\nCOHORT VALIDATION")
print("-----------------")

september_df.select(
    F.min("tpep_pickup_datetime").alias("earliest_pickup"),
    F.max("tpep_pickup_datetime").alias("latest_pickup"),
    F.count("*").alias("total_records")
).show(truncate=False)

outside_september = september_df.filter(
    (F.month("tpep_pickup_datetime") != 9) |
    (F.year("tpep_pickup_datetime") != 2026)
).count()

print("Records outside September 2026:", outside_september)


# --------------------------------------------------
# 6. SAVE THE COHORT
# --------------------------------------------------

print("\nSaving September cohort...")

september_df.write \
    .mode("overwrite") \
    .parquet(str(OUTPUT_PATH))

print("Cohort saved successfully.")
print("Output location:", OUTPUT_PATH)


# --------------------------------------------------
# 7. READ BACK AND VERIFY
# --------------------------------------------------

print("\nVERIFYING SAVED DATASET")
print("-----------------------")

saved_df = spark.read.parquet(str(OUTPUT_PATH))

saved_count = saved_df.count()

print("Saved dataset records:", saved_count)
print("Original cohort records:", september_count)

if saved_count == september_count and outside_september == 0:
    print("\nVALIDATION PASSED")
else:
    print("\nVALIDATION FAILED - CHECK THE OUTPUT")


print("\n========== PHASE 2 - STEP 1 COMPLETE ==========")

spark.stop()
