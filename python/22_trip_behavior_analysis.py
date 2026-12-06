
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ============================================================
# URBANPULSE
# PHASE 4: TRIP BEHAVIOR ANALYTICS
# ============================================================

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Trip_Behavior_Analytics")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

INPUT_PATH = (
    "dataset/processed/final_features/"
    "trip_analysis_final_features.parquet"
)

OUTPUT_PATH = "results/analytics/trip_behavior"

print("\n========== URBANPULSE ==========")
print("PHASE 4: TRIP BEHAVIOR ANALYTICS")
print("================================\n")

# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------

trips = spark.read.parquet(INPUT_PATH)

print("Total valid-duration trips:", trips.count())

# ------------------------------------------------------------
# 2. OVERALL TRIP CHARACTERISTICS
# ------------------------------------------------------------

print("\n================================")
print("1. OVERALL TRIP CHARACTERISTICS")
print("================================")

overall = trips.agg(
    F.count("*").alias("total_trips"),
    F.avg("trip_distance").alias("average_distance_miles"),
    F.avg("trip_duration_minutes").alias("average_duration_minutes"),
    F.avg("average_speed_mph").alias("average_speed_mph"),
    F.min("trip_distance").alias("minimum_distance"),
    F.max("trip_distance").alias("maximum_distance"),
    F.min("trip_duration_minutes").alias("minimum_duration"),
    F.max("trip_duration_minutes").alias("maximum_duration")
)

overall.show(truncate=False)

# ------------------------------------------------------------
# 3. DISTANCE CATEGORY DISTRIBUTION
# ------------------------------------------------------------

print("\n================================")
print("2. DISTANCE CATEGORY DISTRIBUTION")
print("================================")

distance_distribution = (
    trips
    .groupBy("distance_category")
    .agg(
        F.count("*").alias("total_trips"),
        F.avg("trip_distance").alias("average_distance"),
        F.avg("trip_duration_minutes").alias("average_duration"),
        F.avg("average_speed_mph").alias("average_speed")
    )
    .withColumn(
        "percentage",
        F.round(
            F.col("total_trips")
            / F.lit(trips.count()) * 100,
            2
        )
    )
    .orderBy("distance_category")
)

distance_distribution.show(truncate=False)

# ------------------------------------------------------------
# 4. DURATION CATEGORY DISTRIBUTION
# ------------------------------------------------------------

print("\n================================")
print("3. DURATION CATEGORY DISTRIBUTION")
print("================================")

duration_distribution = (
    trips
    .groupBy("duration_category")
    .agg(
        F.count("*").alias("total_trips"),
        F.avg("trip_duration_minutes").alias("average_duration"),
        F.avg("trip_distance").alias("average_distance"),
        F.avg("average_speed_mph").alias("average_speed")
    )
    .withColumn(
        "percentage",
        F.round(
            F.col("total_trips")
            / F.lit(trips.count()) * 100,
            2
        )
    )
    .orderBy("duration_category")
)

duration_distribution.show(truncate=False)

# ------------------------------------------------------------
# 5. BOROUGH-WISE TRIP CHARACTERISTICS
# ------------------------------------------------------------

print("\n================================")
print("4. BOROUGH-WISE TRIP CHARACTERISTICS")
print("================================")

borough_behavior = (
    trips
    .groupBy("pickup_borough")
    .agg(
        F.count("*").alias("total_trips"),
        F.avg("trip_distance").alias("average_distance"),
        F.avg("trip_duration_minutes").alias("average_duration"),
        F.avg("average_speed_mph").alias("average_speed")
    )
    .orderBy(F.desc("total_trips"))
)

borough_behavior.show(truncate=False)

# ------------------------------------------------------------
# 6. LONG-DISTANCE TRIP ANALYSIS
# ------------------------------------------------------------

print("\n================================")
print("5. LONG-DISTANCE TRIP ANALYSIS")
print("================================")

long_distance = (
    trips
    .filter(F.col("trip_distance") > 15)
    .groupBy("pickup_borough")
    .agg(
        F.count("*").alias("long_distance_trips"),
        F.avg("trip_distance").alias("average_distance"),
        F.avg("trip_duration_minutes").alias("average_duration"),
        F.avg("average_speed_mph").alias("average_speed")
    )
    .orderBy(F.desc("long_distance_trips"))
)

long_distance.show(truncate=False)

# ------------------------------------------------------------
# 7. DISTANCE AND DURATION RELATIONSHIP
# ------------------------------------------------------------

print("\n================================")
print("6. DISTANCE VS DURATION ANALYSIS")
print("================================")

distance_duration = (
    trips
    .groupBy("distance_category")
    .agg(
        F.avg("trip_distance").alias("average_distance"),
        F.avg("trip_duration_minutes").alias("average_duration"),
        F.avg("average_speed_mph").alias("average_speed"),
        F.count("*").alias("total_trips")
    )
    .orderBy("average_distance")
)

distance_duration.show(truncate=False)

correlation = trips.stat.corr(
    "trip_distance",
    "trip_duration_minutes"
)

print("\nDistance-duration correlation:", correlation)

# ------------------------------------------------------------
# 8. SPEED ANOMALY SUMMARY
# ------------------------------------------------------------

print("\n================================")
print("7. SPEED ANOMALY SUMMARY")
print("================================")

speed_summary = trips.agg(
    F.count(
        F.when(F.col("average_speed_mph") > 60, 1)
    ).alias("trips_above_60_mph"),

    F.count(
        F.when(F.col("average_speed_mph") > 100, 1)
    ).alias("trips_above_100_mph"),

    F.max("average_speed_mph").alias("maximum_speed_mph")
)

speed_summary.show(truncate=False)

# ------------------------------------------------------------
# 9. SAVE ANALYTICS RESULTS
# ------------------------------------------------------------

print("\n================================")
print("8. SAVING TRIP BEHAVIOR RESULTS")
print("================================")

distance_distribution.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/distance_distribution"
)

duration_distribution.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/duration_distribution"
)

borough_behavior.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/borough_behavior"
)

long_distance.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/long_distance_analysis"
)

distance_duration.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/distance_duration_analysis"
)

speed_summary.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/speed_summary"
)

print("\n================================")
print("TRIP BEHAVIOR ANALYTICS COMPLETED")
print("================================")

print("Results saved under:", OUTPUT_PATH)

spark.stop()
