
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ============================================
# URBANPULSE
# PHASE 2.2: OUTLIER INVESTIGATION
# ============================================

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Outlier_Investigation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "september_quality_flags.parquet"
)

df = spark.read.parquet(str(INPUT_PATH))

print("\n========== URBANPULSE ==========")
print("PHASE 2.2: OUTLIER INVESTIGATION")
print("================================")

# --------------------------------------------
# 1. MORE PRECISE PERCENTILES
# --------------------------------------------

print("\n1. REFINED PERCENTILE ANALYSIS")
print("--------------------------------")

columns = [
    "trip_distance",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "trip_duration_seconds"
]

percentiles = [0.90, 0.95, 0.99, 0.999]

results = df.approxQuantile(
    columns,
    percentiles,
    0.001
)

for column, values in zip(columns, results):

    print(f"\n{column}")

    for p, value in zip(percentiles, values):
        print(f"P{p * 100:.1f}: {value:.4f}")

# --------------------------------------------
# 2. EXTREMELY LONG DISTANCE RECORDS
# --------------------------------------------

print("\n\n2. TOP 20 TRIPS BY DISTANCE")
print("----------------------------")

df.orderBy(
    F.col("trip_distance").desc()
).select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "trip_duration_seconds",
    "fare_amount",
    "total_amount",
    "PULocationID",
    "DOLocationID"
).show(20, False)

# --------------------------------------------
# 3. HIGHEST FARES
# --------------------------------------------

print("\n3. TOP 20 HIGHEST FARES")
print("------------------------")

df.orderBy(
    F.col("fare_amount").desc()
).select(
    "trip_distance",
    "trip_duration_seconds",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "payment_type"
).show(20, False)

# --------------------------------------------
# 4. LOWEST FARES
# --------------------------------------------

print("\n4. TOP 20 LOWEST FARES")
print("-----------------------")

df.orderBy(
    F.col("fare_amount").asc()
).select(
    "trip_distance",
    "trip_duration_seconds",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "payment_type"
).show(20, False)

# --------------------------------------------
# 5. HIGHEST TOTAL AMOUNTS
# --------------------------------------------

print("\n5. TOP 20 HIGHEST TOTAL AMOUNTS")
print("--------------------------------")

df.orderBy(
    F.col("total_amount").desc()
).select(
    "trip_distance",
    "trip_duration_seconds",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "payment_type"
).show(20, False)

# --------------------------------------------
# 6. LONG-DURATION TRIPS
# --------------------------------------------

print("\n6. TOP 20 LONGEST TRIPS")
print("------------------------")

df.orderBy(
    F.col("trip_duration_seconds").desc()
).select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_duration_seconds",
    "trip_distance",
    "fare_amount",
    "total_amount"
).show(20, False)

# --------------------------------------------
# 7. SUMMARY OF IMPORTANT CONDITIONS
# --------------------------------------------

print("\n7. EXTREME VALUE COUNTS")
print("------------------------")

conditions = [
    ("Distance > 100 miles",
     F.col("trip_distance") > 100),

    ("Distance > 500 miles",
     F.col("trip_distance") > 500),

    ("Fare < 0",
     F.col("fare_amount") < 0),

    ("Fare > 500",
     F.col("fare_amount") > 500),

    ("Total amount < 0",
     F.col("total_amount") < 0),

    ("Total amount > 500",
     F.col("total_amount") > 500),

    ("Tip < 0",
     F.col("tip_amount") < 0),

    ("Duration > 24 hours",
     F.col("trip_duration_seconds") > 86400),

    ("Duration > 12 hours",
     F.col("trip_duration_seconds") > 43200)
]

summary = df.agg(
    *[
        F.sum(
            F.when(condition, 1).otherwise(0)
        ).alias(name)
        for name, condition in conditions
    ]
).collect()[0]

for name, _ in conditions:
    print(f"{name:<25}: {summary[name]:,}")

print("\n================================")
print("OUTLIER INVESTIGATION COMPLETED")
print("ANALYSIS ONLY - NO DATA MODIFIED")
print("================================")

spark.stop()
