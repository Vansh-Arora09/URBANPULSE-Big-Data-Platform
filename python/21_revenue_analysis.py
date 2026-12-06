
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ============================================================
# URBANPULSE
# PHASE 4: DISTRIBUTED REVENUE ANALYTICS
# ============================================================

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Revenue_Analytics")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

BASE_PATH = "dataset/processed"
RESULT_PATH = "results/analytics/revenue"

REVENUE_PATH = f"{BASE_PATH}/revenue_analysis_final.parquet"
LOOKUP_PATH = f"{BASE_PATH}/../raw/taxi_zone_lookup.csv"

print("\n========== URBANPULSE ==========")
print("PHASE 4: REVENUE ANALYTICS")
print("================================\n")

# ------------------------------------------------------------
# 1. LOAD REVENUE DATASET
# ------------------------------------------------------------

revenue = spark.read.parquet(REVENUE_PATH)

print("Revenue dataset loaded")
print("Total eligible trips:", revenue.count())

# ------------------------------------------------------------
# 2. LOAD TAXI ZONE REFERENCE DATA
# ------------------------------------------------------------

lookup = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(LOOKUP_PATH)
    .select(
        F.col("LocationID").cast("int").alias("PULocationID"),
        F.col("Borough").alias("pickup_borough"),
        F.col("Zone").alias("pickup_zone")
    )
)

# Join pickup borough and zone with revenue records
revenue = revenue.join(
    lookup,
    on="PULocationID",
    how="left"
)

# ------------------------------------------------------------
# 3. DERIVE PICKUP HOUR
# ------------------------------------------------------------

revenue = revenue.withColumn(
    "pickup_hour",
    F.hour("tpep_pickup_datetime")
)

# ------------------------------------------------------------
# 4. OVERALL REVENUE SUMMARY
# ------------------------------------------------------------

print("\n================================")
print("1. OVERALL REVENUE SUMMARY")
print("================================")

overall = revenue.agg(
    F.count("*").alias("total_trips"),
    F.sum("fare_amount").alias("total_fare_revenue"),
    F.sum("total_amount").alias("total_trip_amount"),
    F.avg("fare_amount").alias("average_fare"),
    F.avg("total_amount").alias("average_trip_amount"),
    F.sum("tip_amount").alias("total_tip_amount"),
    F.avg("tip_amount").alias("average_tip"),
    F.sum(
        F.when(F.col("tip_amount") > 0, F.col("tip_amount"))
        .otherwise(0)
    ).alias("positive_tip_amount"),
    F.count(
        F.when(F.col("tip_amount") < 0, 1)
    ).alias("negative_tip_records")
)

overall.show(truncate=False)

# ------------------------------------------------------------
# 5. BOROUGH-WISE REVENUE ANALYSIS
# ------------------------------------------------------------

print("\n================================")
print("2. BOROUGH-WISE REVENUE")
print("================================")

borough_revenue = (
    revenue
    .groupBy("pickup_borough")
    .agg(
        F.count("*").alias("total_trips"),
        F.sum("fare_amount").alias("total_fare_revenue"),
        F.sum("total_amount").alias("total_trip_amount"),
        F.avg("fare_amount").alias("average_fare"),
        F.avg("total_amount").alias("average_trip_amount"),
        F.avg("tip_amount").alias("average_tip")
    )
    .withColumn(
        "revenue_share_percent",
        F.round(
            F.col("total_trip_amount")
            / F.sum("total_trip_amount").over(
                __import__("pyspark").sql.Window.partitionBy()
            ) * 100,
            2
        )
    )
    .orderBy(F.desc("total_trip_amount"))
)

borough_revenue.show(truncate=False)

# ------------------------------------------------------------
# 6. ZONE-WISE REVENUE ANALYSIS
# ------------------------------------------------------------

print("\n================================")
print("3. TOP 20 REVENUE-GENERATING ZONES")
print("================================")

zone_revenue = (
    revenue
    .groupBy("PULocationID", "pickup_borough", "pickup_zone")
    .agg(
        F.count("*").alias("total_trips"),
        F.sum("fare_amount").alias("total_fare_revenue"),
        F.sum("total_amount").alias("total_trip_amount"),
        F.avg("total_amount").alias("average_trip_amount"),
        F.avg("tip_amount").alias("average_tip")
    )
    .orderBy(F.desc("total_trip_amount"))
)

zone_revenue.show(20, truncate=False)

# ------------------------------------------------------------
# 7. HOURLY REVENUE ANALYSIS
# ------------------------------------------------------------

print("\n================================")
print("4. HOURLY REVENUE ANALYSIS")
print("================================")

hourly_revenue = (
    revenue
    .groupBy("pickup_hour")
    .agg(
        F.count("*").alias("total_trips"),
        F.sum("fare_amount").alias("total_fare_revenue"),
        F.sum("total_amount").alias("total_trip_amount"),
        F.avg("total_amount").alias("average_trip_amount"),
        F.avg("tip_amount").alias("average_tip")
    )
    .orderBy("pickup_hour")
)

hourly_revenue.show(24, truncate=False)

# ------------------------------------------------------------
# 8. SAVE ANALYTICS RESULTS
# ------------------------------------------------------------

print("\n================================")
print("5. SAVING REVENUE ANALYTICS")
print("================================")

overall.write.mode("overwrite").parquet(
    f"{RESULT_PATH}/overall_revenue"
)

borough_revenue.write.mode("overwrite").parquet(
    f"{RESULT_PATH}/borough_revenue"
)

zone_revenue.write.mode("overwrite").parquet(
    f"{RESULT_PATH}/zone_revenue"
)

hourly_revenue.write.mode("overwrite").parquet(
    f"{RESULT_PATH}/hourly_revenue"
)

# ------------------------------------------------------------
# 9. COMPLETION
# ------------------------------------------------------------

print("\n================================")
print("REVENUE ANALYTICS COMPLETED")
print("================================")

print("Results saved under:", RESULT_PATH)

spark.stop()
