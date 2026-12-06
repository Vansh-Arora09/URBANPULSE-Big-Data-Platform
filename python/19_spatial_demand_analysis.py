
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import os

# ============================================
# URBANPULSE
# PHASE 4: SPATIAL DEMAND ANALYSIS
# ============================================

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Spatial_Demand_Analysis")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# --------------------------------------------
# 1. Define input and output paths
# --------------------------------------------

input_path = (
    "dataset/processed/final_features/"
    "pickup_demand_final_features.parquet"
)

output_dir = "results/analytics/spatial_demand"

os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------
# 2. Load pickup demand dataset
# --------------------------------------------

df = spark.read.parquet(input_path)

print("\n========== URBANPULSE ==========")
print("PHASE 4: SPATIAL DEMAND ANALYSIS")
print("================================")

total_records = df.count()

print("\nTotal pickup records:", total_records)

# The dataset represents September 2026.
# Average daily demand uses all 30 calendar days.
days_in_month = 30

# --------------------------------------------
# 3. Borough-wise pickup demand
# --------------------------------------------

print("\n1. BOROUGH-WISE PICKUP DEMAND")
print("-----------------------------")

borough_demand = (
    df
    .groupBy("pickup_borough")
    .agg(
        F.count("*").alias("total_pickups")
    )
    .withColumn(
        "demand_share_percent",
        F.round(
            F.col("total_pickups") * 100 / total_records,
            2
        )
    )
    .withColumn(
        "average_pickups_per_day",
        F.round(
            F.col("total_pickups") / days_in_month,
            2
        )
    )
    .orderBy(
        F.desc("total_pickups")
    )
)

borough_demand.show(50, False)

borough_output = os.path.join(
    output_dir,
    "borough_wise_demand.parquet"
)

borough_demand.write.mode("errorifexists").parquet(
    borough_output
)

# --------------------------------------------
# 4. Zone-wise pickup demand
# --------------------------------------------

print("\n2. ZONE-WISE PICKUP DEMAND")
print("--------------------------")

zone_demand = (
    df
    .groupBy(
        "pickup_borough",
        "PULocationID",
        "pickup_zone"
    )
    .agg(
        F.count("*").alias("total_pickups")
    )
    .withColumn(
        "demand_share_percent",
        F.round(
            F.col("total_pickups") * 100 / total_records,
            4
        )
    )
    .withColumn(
        "average_pickups_per_day",
        F.round(
            F.col("total_pickups") / days_in_month,
            2
        )
    )
)

# Rank zones by total pickup demand.
ranking_window = Window.orderBy(
    F.desc("total_pickups")
)

zone_demand = (
    zone_demand
    .withColumn(
        "demand_rank",
        F.dense_rank().over(ranking_window)
    )
    .orderBy(
        F.asc("demand_rank")
    )
)

print("\nTOP 20 PICKUP ZONES")
zone_demand.show(20, False)

zone_output = os.path.join(
    output_dir,
    "zone_wise_demand.parquet"
)

zone_demand.write.mode("errorifexists").parquet(
    zone_output
)

# --------------------------------------------
# 5. Identify borough with highest demand
# --------------------------------------------

print("\n3. HIGHEST-DEMAND BOROUGH")
print("-------------------------")

top_borough = borough_demand.first()

if top_borough:
    print("Borough:", top_borough["pickup_borough"])
    print("Total pickups:", top_borough["total_pickups"])
    print(
        "Demand share:",
        top_borough["demand_share_percent"],
        "%"
    )

# --------------------------------------------
# 6. Identify busiest pickup zone
# --------------------------------------------

print("\n4. HIGHEST-DEMAND PICKUP ZONE")
print("-----------------------------")

top_zone = zone_demand.first()

if top_zone:
    print("Zone:", top_zone["pickup_zone"])
    print("Borough:", top_zone["pickup_borough"])
    print("Location ID:", top_zone["PULocationID"])
    print("Total pickups:", top_zone["total_pickups"])
    print("Demand rank:", top_zone["demand_rank"])

# --------------------------------------------
# 7. Save a CSV copy for easy inspection
# --------------------------------------------

borough_csv = os.path.join(
    output_dir,
    "borough_wise_demand_csv"
)

zone_csv = os.path.join(
    output_dir,
    "zone_wise_demand_csv"
)

borough_demand.coalesce(1).write.mode(
    "errorifexists"
).option("header", True).csv(borough_csv)

zone_demand.coalesce(1).write.mode(
    "errorifexists"
).option("header", True).csv(zone_csv)

# --------------------------------------------
# 8. Final summary
# --------------------------------------------

print("\n========================================")
print("SPATIAL DEMAND ANALYSIS COMPLETED")
print("========================================")

print("Total pickup records analysed:", total_records)
print("Borough summary saved:", borough_output)
print("Zone summary saved:", zone_output)
print("CSV summaries saved under:", output_dir)

print("========================================")

spark.stop()
