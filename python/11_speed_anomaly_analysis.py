
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# --------------------------------------------------
# URBANPULSE
# PHASE 2: SPEED-BASED OUTLIER ANALYSIS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "september_quality_flags.parquet"
)

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Speed_Anomaly_Analysis")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(str(INPUT_PATH))

# Calculate average speed only when duration is positive.
df = df.withColumn(
    "average_speed_mph",
    F.when(
        F.col("trip_duration_seconds") > 0,
        F.col("trip_distance") /
        (F.col("trip_duration_seconds") / 3600)
    )
)

print("\n========== URBANPULSE ==========")
print("PHASE 2: SPEED-BASED OUTLIER ANALYSIS")
print("================================")

print("\nTOTAL RECORDS:", df.count())

# Examine different speed thresholds.
print("\n1. AVERAGE SPEED ANOMALY COUNTS")

speed_conditions = [
    ("Above 100 mph", 100),
    ("Above 150 mph", 150),
    ("Above 200 mph", 200),
]

for label, threshold in speed_conditions:

    count = df.filter(
        F.col("average_speed_mph") > threshold
    ).count()

    print(label, ":", count)


# Inspect the most extreme average speeds.
print("\n2. TOP 30 HIGHEST AVERAGE SPEEDS")

df.filter(
    F.col("average_speed_mph").isNotNull()
).orderBy(
    F.col("average_speed_mph").desc()
).select(
    "tpep_pickup_datetime",
    "trip_duration_seconds",
    "trip_distance",
    "average_speed_mph",
    "fare_amount",
    "total_amount",
    "PULocationID",
    "DOLocationID"
).show(30, False)


# Separate long-distance trips with plausible speeds.
print("\n3. LONG-DISTANCE TRIPS WITH SPEED AT OR BELOW 100 MPH")

df.filter(
    (F.col("trip_distance") > 100) &
    (F.col("average_speed_mph") <= 100)
).select(
    "trip_distance",
    "trip_duration_seconds",
    "average_speed_mph",
    "fare_amount",
    "total_amount",
    "PULocationID",
    "DOLocationID"
).orderBy(
    F.col("trip_distance").desc()
).show(30, False)


# Check extremely high fares with short or zero trips.
print("\n4. HIGH FARE WITH VERY SHORT TRIPS")

df.filter(
    (F.col("fare_amount") > 500) &
    (
        (F.col("trip_distance") <= 1) |
        (F.col("trip_duration_seconds") <= 60)
    )
).select(
    "trip_distance",
    "trip_duration_seconds",
    "fare_amount",
    "total_amount",
    "payment_type"
).show(50, False)


print("\n================================")
print("SPEED ANOMALY ANALYSIS COMPLETED")
print("No records were modified or deleted.")
print("================================")

spark.stop()
