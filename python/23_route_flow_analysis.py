
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ============================================================
# URBANPULSE
# PHASE 4: ROUTE FLOW ANALYTICS
# ============================================================

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Route_Flow_Analytics")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

INPUT_PATH = (
    "dataset/processed/final_features/"
    "trip_analysis_final_features.parquet"
)

OUTPUT_PATH = "results/analytics/route_flow"

print("\n========== URBANPULSE ==========")
print("PHASE 4: ROUTE FLOW ANALYTICS")
print("================================\n")

# ------------------------------------------------------------
# 1. LOAD TRIP DATASET
# ------------------------------------------------------------

trips = spark.read.parquet(INPUT_PATH)

total_trips = trips.count()

print("Total trips:", total_trips)

# ------------------------------------------------------------
# 2. ZONE-TO-ZONE ROUTE FLOW
# ------------------------------------------------------------

print("\n================================")
print("1. TOP 20 ZONE-TO-ZONE ROUTES")
print("================================")

route_flow = (
    trips
    .groupBy(
        "PULocationID",
        "pickup_zone",
        "pickup_borough",
        "DOLocationID",
        "dropoff_zone",
        "dropoff_borough"
    )
    .agg(
        F.count("*").alias("total_trips"),
        F.avg("trip_distance").alias("average_distance"),
        F.avg("trip_duration_minutes").alias("average_duration"),
        F.avg("total_amount").alias("average_trip_amount")
    )
    .orderBy(F.desc("total_trips"))
)

route_flow.show(20, truncate=False)

# ------------------------------------------------------------
# 3. BOROUGH-TO-BOROUGH MOVEMENT
# ------------------------------------------------------------

print("\n================================")
print("2. BOROUGH-TO-BOROUGH MOVEMENT")
print("================================")

borough_flow = (
    trips
    .groupBy(
        "pickup_borough",
        "dropoff_borough"
    )
    .agg(
        F.count("*").alias("total_trips"),
        F.avg("trip_distance").alias("average_distance"),
        F.avg("trip_duration_minutes").alias("average_duration"),
        F.avg("total_amount").alias("average_trip_amount")
    )
    .orderBy(F.desc("total_trips"))
)

borough_flow.show(30, truncate=False)

# ------------------------------------------------------------
# 4. INTRA-BOROUGH VS INTER-BOROUGH TRIPS
# ------------------------------------------------------------

print("\n================================")
print("3. INTRA VS INTER BOROUGH TRIPS")
print("================================")

trips_with_movement_type = trips.withColumn(
    "movement_type",
    F.when(
        F.col("pickup_borough") == F.col("dropoff_borough"),
        "Intra-Borough"
    ).otherwise("Inter-Borough")
)

movement_summary = (
    trips_with_movement_type
    .groupBy("movement_type")
    .agg(
        F.count("*").alias("total_trips"),
        F.avg("trip_distance").alias("average_distance"),
        F.avg("trip_duration_minutes").alias("average_duration"),
        F.avg("total_amount").alias("average_trip_amount")
    )
    .withColumn(
        "percentage",
        F.round(
            F.col("total_trips") / F.lit(total_trips) * 100,
            2
        )
    )
)

movement_summary.show(truncate=False)

# ------------------------------------------------------------
# 5. MOST POPULAR DESTINATION ZONES
# ------------------------------------------------------------

print("\n================================")
print("4. TOP 20 DESTINATION ZONES")
print("================================")

destination_flow = (
    trips
    .groupBy(
        "DOLocationID",
        "dropoff_zone",
        "dropoff_borough"
    )
    .agg(
        F.count("*").alias("total_arrivals"),
        F.avg("trip_distance").alias("average_distance"),
        F.avg("trip_duration_minutes").alias("average_duration")
    )
    .orderBy(F.desc("total_arrivals"))
)

destination_flow.show(20, truncate=False)

# ------------------------------------------------------------
# 6. MOST POPULAR ORIGIN ZONES
# ------------------------------------------------------------

print("\n================================")
print("5. TOP 20 ORIGIN ZONES")
print("================================")

origin_flow = (
    trips
    .groupBy(
        "PULocationID",
        "pickup_zone",
        "pickup_borough"
    )
    .agg(
        F.count("*").alias("total_departures"),
        F.avg("trip_distance").alias("average_distance"),
        F.avg("trip_duration_minutes").alias("average_duration")
    )
    .orderBy(F.desc("total_departures"))
)

origin_flow.show(20, truncate=False)

# ------------------------------------------------------------
# 7. SAME-ZONE TRIPS
# ------------------------------------------------------------

print("\n================================")
print("6. SAME-ZONE TRIPS")
print("================================")

same_zone_summary = (
    trips
    .withColumn(
        "same_zone_trip",
        F.col("PULocationID") == F.col("DOLocationID")
    )
    .groupBy("same_zone_trip")
    .agg(
        F.count("*").alias("total_trips"),
        F.avg("trip_distance").alias("average_distance"),
        F.avg("trip_duration_minutes").alias("average_duration")
    )
    .withColumn(
        "percentage",
        F.round(
            F.col("total_trips") / F.lit(total_trips) * 100,
            2
        )
    )
)

same_zone_summary.show(truncate=False)

# ------------------------------------------------------------
# 8. SAVE ROUTE FLOW ANALYTICS
# ------------------------------------------------------------

print("\n================================")
print("7. SAVING ROUTE FLOW RESULTS")
print("================================")

route_flow.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/zone_to_zone_routes"
)

borough_flow.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/borough_to_borough_flow"
)

movement_summary.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/intra_inter_borough"
)

destination_flow.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/destination_zones"
)

origin_flow.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/origin_zones"
)

same_zone_summary.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/same_zone_trips"
)

# ------------------------------------------------------------
# 9. COMPLETION
# ------------------------------------------------------------

print("\n================================")
print("ROUTE FLOW ANALYTICS COMPLETED")
print("================================")

print("Results saved under:", OUTPUT_PATH)

spark.stop()
