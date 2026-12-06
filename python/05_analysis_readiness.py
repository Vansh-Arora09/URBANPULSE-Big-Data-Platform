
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
    .appName("URBANPULSE - Analysis Readiness")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# --------------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------------

print("\n========== URBANPULSE ==========")
print("PHASE 2: ANALYSIS READINESS")
print("================================")

df = spark.read.parquet(str(INPUT_PATH))

total_records = df.count()

print("\nTotal September records:", total_records)


# --------------------------------------------------
# 4. DEFINE ANALYSIS ELIGIBILITY RULES
# --------------------------------------------------

# A. Pickup demand analysis
demand_condition = (
    F.col("tpep_pickup_datetime").isNotNull()
    & F.col("PULocationID").isNotNull()
    & (F.col("PULocationID") > 0)
)


# B. Trip duration analysis
duration_condition = (
    F.col("tpep_pickup_datetime").isNotNull()
    & F.col("tpep_dropoff_datetime").isNotNull()
    & (F.col("trip_duration_seconds") > 0)
    & (F.col("trip_duration_seconds") <= 86400)
)


# C. Revenue analysis
revenue_condition = (
    F.col("fare_amount").isNotNull()
    & F.col("total_amount").isNotNull()
    & (F.col("fare_amount") >= 0)
    & (F.col("total_amount") >= 0)
)


# --------------------------------------------------
# 5. CALCULATE ELIGIBLE RECORDS
# --------------------------------------------------

print("\nANALYSIS READINESS SUMMARY")
print("--------------------------")

readiness = df.select(
    F.when(demand_condition, 1)
    .otherwise(0).alias("demand_eligible"),

    F.when(duration_condition, 1)
    .otherwise(0).alias("duration_eligible"),

    F.when(revenue_condition, 1)
    .otherwise(0).alias("revenue_eligible")
)

readiness.agg(
    F.sum("demand_eligible").alias("demand_records"),
    F.sum("duration_eligible").alias("duration_records"),
    F.sum("revenue_eligible").alias("revenue_records")
).show(truncate=False)


# --------------------------------------------------
# 6. COUNT EXCLUDED RECORDS
# --------------------------------------------------

print("\nRECORDS NOT ELIGIBLE FOR EACH ANALYSIS")
print("--------------------------------------")

readiness.agg(
    F.sum(
        F.when(F.col("demand_eligible") == 0, 1)
        .otherwise(0)
    ).alias("demand_excluded"),

    F.sum(
        F.when(F.col("duration_eligible") == 0, 1)
        .otherwise(0)
    ).alias("duration_excluded"),

    F.sum(
        F.when(F.col("revenue_eligible") == 0, 1)
        .otherwise(0)
    ).alias("revenue_excluded")
).show(truncate=False)


# --------------------------------------------------
# 7. VALIDATION
# --------------------------------------------------

print("\nVALIDATION")
print("----------")

print("Total records:", total_records)

print(
    "Demand eligible:",
    df.filter(demand_condition).count()
)

print(
    "Duration eligible:",
    df.filter(duration_condition).count()
)

print(
    "Revenue eligible:",
    df.filter(revenue_condition).count()
)

print("\n========== ANALYSIS READINESS COMPLETE ==========")

spark.stop()
