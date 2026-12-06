
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pathlib import Path

# --------------------------------------------------
# URBANPULSE - Dataset Exploration and Profiling
# --------------------------------------------------

# 1. Create Spark session
spark = SparkSession.builder \
    .appName("URBANPULSE - Dataset Profiling") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Locate and load the dataset
project_folder = Path(__file__).resolve().parent.parent

dataset_path = (
    project_folder
    / "dataset"
    / "raw"
    / "yellow_tripdata_2026-09.parquet"
)

df = spark.read.parquet(str(dataset_path))

# --------------------------------------------------
# PART 1: DATASET OVERVIEW
# --------------------------------------------------

print("\n========== URBANPULSE ==========")
print("DATASET PROFILING REPORT")
print("================================")

total_records = df.count()
total_columns = len(df.columns)
total_partitions = df.rdd.getNumPartitions()

print("\n1. DATASET OVERVIEW")
print("-------------------")

print("Total records:", total_records)
print("Total columns:", total_columns)
print("Total partitions:", total_partitions)

# --------------------------------------------------
# PART 2: SCHEMA INFORMATION
# --------------------------------------------------

print("\n2. DATASET SCHEMA")
print("-----------------")

df.printSchema()

# --------------------------------------------------
# PART 3: MISSING VALUE ANALYSIS
# --------------------------------------------------

print("\n3. MISSING VALUE ANALYSIS")
print("-------------------------")

missing_values = []

for column in df.columns:

    missing_count = df.filter(
        F.col(column).isNull()
    ).count()

    missing_percentage = (
        missing_count / total_records
    ) * 100 if total_records > 0 else 0

    missing_values.append(
        (column, missing_count, round(missing_percentage, 2))
    )

missing_df = spark.createDataFrame(
    missing_values,
    ["Column", "Missing_Count", "Missing_Percentage"]
)

missing_df.orderBy(
    F.desc("Missing_Count")
).show(30, truncate=False)

# --------------------------------------------------
# PART 4: DUPLICATE RECORD ANALYSIS
# --------------------------------------------------

print("\n4. DUPLICATE RECORD ANALYSIS")
print("----------------------------")

distinct_records = df.distinct().count()

duplicate_records = total_records - distinct_records

print("Total records:", total_records)
print("Distinct records:", distinct_records)
print("Duplicate records:", duplicate_records)

# --------------------------------------------------
# PART 5: DATE RANGE ANALYSIS
# --------------------------------------------------

print("\n5. DATE RANGE ANALYSIS")
print("----------------------")

df.select(
    F.min("tpep_pickup_datetime").alias("Earliest_Pickup"),
    F.max("tpep_pickup_datetime").alias("Latest_Pickup"),
    F.min("tpep_dropoff_datetime").alias("Earliest_Dropoff"),
    F.max("tpep_dropoff_datetime").alias("Latest_Dropoff")
).show(truncate=False)

# --------------------------------------------------
# PART 6: NUMERICAL STATISTICS
# --------------------------------------------------

print("\n6. NUMERICAL DATA STATISTICS")
print("----------------------------")

df.select(
    "passenger_count",
    "trip_distance",
    "fare_amount",
    "tip_amount",
    "total_amount"
).describe().show(truncate=False)

# --------------------------------------------------
# END OF PROFILING
# --------------------------------------------------

print("\n================================")
print("DATASET PROFILING COMPLETED")
print("================================")


# --------------------------------------------------
# PART 7: DETAILED DATA QUALITY INVESTIGATION
# --------------------------------------------------

print("\n7. DATA QUALITY INVESTIGATION")
print("-----------------------------")

# Select trips with September 2026 pickup dates
september_df = df.filter(
    (F.year("tpep_pickup_datetime") == 2026) &
    (F.month("tpep_pickup_datetime") == 9)
)

print("September study records:", september_df.count())

# Calculate trip duration in seconds
september_df = september_df.withColumn(
    "trip_duration_seconds",
    F.timestamp_diff(
        "SECOND",
        F.col("tpep_pickup_datetime"),
        F.col("tpep_dropoff_datetime")
    )
)

# Count different data quality conditions
quality_report = september_df.agg(

    F.sum(
        F.when(F.col("tpep_pickup_datetime").isNull(), 1)
        .otherwise(0)
    ).alias("Missing pickup timestamps"),

    F.sum(
        F.when(F.col("tpep_dropoff_datetime").isNull(), 1)
        .otherwise(0)
    ).alias("Missing dropoff timestamps"),

    F.sum(
        F.when(
            F.col("tpep_pickup_datetime") >
            F.col("tpep_dropoff_datetime"), 1
        ).otherwise(0)
    ).alias("Pickup after dropoff"),

    F.sum(
        F.when(
            F.col("trip_duration_seconds") <= 0, 1
        ).otherwise(0)
    ).alias("Non-positive trip duration"),

    F.sum(
        F.when(F.col("trip_distance") == 0, 1)
        .otherwise(0)
    ).alias("Zero distance"),

    F.sum(
        F.when(F.col("trip_distance") < 0, 1)
        .otherwise(0)
    ).alias("Negative distance"),

    F.sum(
        F.when(F.col("fare_amount") < 0, 1)
        .otherwise(0)
    ).alias("Negative fare"),

    F.sum(
        F.when(F.col("total_amount") < 0, 1)
        .otherwise(0)
    ).alias("Negative total amount"),

    F.sum(
        F.when(F.col("tip_amount") < 0, 1)
        .otherwise(0)
    ).alias("Negative tip"),

    F.sum(
        F.when(F.col("passenger_count") == 0, 1)
        .otherwise(0)
    ).alias("Zero passenger count"),

    F.sum(
        F.when(F.col("passenger_count").isNull(), 1)
        .otherwise(0)
    ).alias("Missing passenger count")

)

quality_report.show(truncate=False)

# Display trip duration statistics
print("\nTRIP DURATION STATISTICS")
print("------------------------")

september_df.select(
    "trip_duration_seconds"
).describe().show(truncate=False)

# --------------------------------------------------
# PART 8: INVESTIGATION OF UNUSUAL RECORDS
# --------------------------------------------------

print("\n8. INVESTIGATION OF UNUSUAL RECORDS")
print("-----------------------------------")

# A. Zero-duration trips
print("\nA. ZERO-DURATION TRIPS")

september_df.filter(
    F.col("trip_duration_seconds") == 0
).select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "fare_amount",
    "PULocationID",
    "DOLocationID"
).show(10, truncate=False)


# B. Extremely long trips (more than 24 hours)
print("\nB. TRIPS LONGER THAN 24 HOURS")

september_df.filter(
    F.col("trip_duration_seconds") > 86400
).select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_duration_seconds",
    "trip_distance",
    "fare_amount"
).show(10, truncate=False)


# C. Extremely large trip distances (more than 100 miles)
print("\nC. TRIPS WITH DISTANCE ABOVE 100 MILES")

september_df.filter(
    F.col("trip_distance") > 100
).select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "fare_amount",
    "total_amount"
).show(10, truncate=False)


# D. Negative fare records
print("\nD. NEGATIVE FARE RECORDS")

september_df.filter(
    F.col("fare_amount") < 0
).select(
    "fare_amount",
    "tip_amount",
    "total_amount",
    "payment_type",
    "PULocationID",
    "DOLocationID"
).show(10, truncate=False)

# --------------------------------------------------
# PART 9: ANOMALY COUNT AND PAYMENT ANALYSIS
# --------------------------------------------------

print("\n9. ANOMALY COUNT AND PAYMENT ANALYSIS")
print("-------------------------------------")

# A. Count important anomalies
print("\nA. ANOMALY COUNTS")

print("Zero-duration trips:",
      september_df.filter(
          F.col("trip_duration_seconds") == 0
      ).count())

print("Trips longer than 24 hours:",
      september_df.filter(
          F.col("trip_duration_seconds") > 86400
      ).count())

print("Trips above 100 miles:",
      september_df.filter(
          F.col("trip_distance") > 100
      ).count())

print("Negative fare records:",
      september_df.filter(
          F.col("fare_amount") < 0
      ).count())


# B. Negative fare distribution by payment type
print("\nB. NEGATIVE FARES BY PAYMENT TYPE")

september_df.filter(
    F.col("fare_amount") < 0
).groupBy("payment_type").agg(
    F.count("*").alias("Record_Count"),
    F.min("fare_amount").alias("Minimum_Fare"),
    F.max("fare_amount").alias("Maximum_Fare")
).orderBy("payment_type").show(truncate=False)


# C. Extremely long trips and their distances
print("\nC. LONG TRIPS WITH DISTANCE ANALYSIS")

september_df.filter(
    F.col("trip_duration_seconds") > 86400
).select(
    "trip_duration_seconds",
    "trip_distance",
    "fare_amount",
    "total_amount"
).orderBy(
    F.desc("trip_duration_seconds")
).show(10, truncate=False)


# D. Records having both extreme distance and duration
print("\nD. EXTREME DISTANCE AND DURATION TOGETHER")

september_df.filter(
    (F.col("trip_distance") > 100) &
    (F.col("trip_duration_seconds") > 86400)
).select(
    "trip_duration_seconds",
    "trip_distance",
    "fare_amount",
    "total_amount"
).show(10, truncate=False)

spark.stop()
