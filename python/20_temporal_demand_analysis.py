
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import os

# ============================================
# URBANPULSE
# PHASE 4: TEMPORAL DEMAND ANALYSIS
# ============================================

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Temporal_Demand_Analysis")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# --------------------------------------------
# 1. Input and output paths
# --------------------------------------------

input_path = (
    "dataset/processed/final_features/"
    "pickup_demand_final_features.parquet"
)

output_dir = "results/analytics/temporal_demand"

os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------
# 2. Load pickup demand dataset
# --------------------------------------------

df = spark.read.parquet(input_path)

total_records = df.count()

print("\n========== URBANPULSE ==========")
print("PHASE 4: TEMPORAL DEMAND ANALYSIS")
print("================================")

print("\nTotal pickup records:", total_records)

days_in_month = 30

# --------------------------------------------
# 3. Hour-wise pickup demand
# --------------------------------------------

print("\n1. HOUR-WISE PICKUP DEMAND")
print("--------------------------")

hourly_demand = (
    df
    .groupBy("pickup_hour")
    .agg(
        F.count("*").alias("total_pickups")
    )
    .withColumn(
        "average_pickups_per_day",
        F.round(
            F.col("total_pickups") / days_in_month,
            2
        )
    )
    .withColumn(
        "demand_share_percent",
        F.round(
            F.col("total_pickups") * 100 / total_records,
            2
        )
    )
    .orderBy("pickup_hour")
)

hourly_demand.show(24, False)

hourly_output = os.path.join(
    output_dir,
    "hourly_demand.parquet"
)

hourly_demand.write.mode("errorifexists").parquet(
    hourly_output
)

# --------------------------------------------
# 4. Daily pickup demand
# --------------------------------------------

print("\n2. DAILY PICKUP DEMAND")
print("----------------------")

daily_demand = (
    df
    .groupBy("pickup_date")
    .agg(
        F.count("*").alias("total_pickups"),
        F.first("pickup_day_name").alias("day_name"),
        F.first("pickup_day_of_week").alias("day_of_week"),
        F.first("is_weekend").alias("is_weekend")
    )
    .orderBy("pickup_date")
)

daily_demand.show(31, False)

daily_output = os.path.join(
    output_dir,
    "daily_demand.parquet"
)

daily_demand.write.mode("errorifexists").parquet(
    daily_output
)

# --------------------------------------------
# 5. Weekday-wise average demand
# --------------------------------------------

print("\n3. WEEKDAY-WISE AVERAGE DEMAND")
print("------------------------------")

weekday_demand = (
    daily_demand
    .groupBy(
        "day_of_week",
        "day_name"
    )
    .agg(
        F.count("*").alias("number_of_occurrences"),
        F.round(
            F.avg("total_pickups"),
            2
        ).alias("average_daily_pickups"),
        F.sum("total_pickups").alias("total_pickups")
    )
    .orderBy("day_of_week")
)

weekday_demand.show(7, False)

weekday_output = os.path.join(
    output_dir,
    "weekday_demand.parquet"
)

weekday_demand.write.mode("errorifexists").parquet(
    weekday_output
)

# --------------------------------------------
# 6. Weekday versus weekend comparison
# --------------------------------------------

print("\n4. WEEKDAY VS WEEKEND DEMAND")
print("----------------------------")

weekend_comparison = (
    daily_demand
    .groupBy("is_weekend")
    .agg(
        F.count("*").alias("number_of_days"),
        F.sum("total_pickups").alias("total_pickups"),
        F.round(
            F.avg("total_pickups"),
            2
        ).alias("average_daily_pickups")
    )
    .withColumn(
        "day_type",
        F.when(
            F.col("is_weekend") == 1,
            "Weekend"
        ).otherwise("Weekday")
    )
    .select(
        "day_type",
        "number_of_days",
        "total_pickups",
        "average_daily_pickups"
    )
    .orderBy("day_type")
)

weekend_comparison.show(10, False)

weekend_output = os.path.join(
    output_dir,
    "weekday_weekend_comparison.parquet"
)

weekend_comparison.write.mode("errorifexists").parquet(
    weekend_output
)

# --------------------------------------------
# 7. Time-period demand analysis
# --------------------------------------------

print("\n5. TIME-PERIOD DEMAND")
print("---------------------")

# Number of hours in each defined period:
# Overnight: 6, Morning: 4, Midday: 6,
# Evening: 4, Night: 4.

time_period_demand = (
    df
    .groupBy("pickup_time_period")
    .agg(
        F.count("*").alias("total_pickups")
    )
    .withColumn(
        "hours_per_day",
        F.when(
            F.col("pickup_time_period") == "Overnight", 6
        ).when(
            F.col("pickup_time_period") == "Morning", 4
        ).when(
            F.col("pickup_time_period") == "Midday", 6
        ).when(
            F.col("pickup_time_period") == "Evening", 4
        ).otherwise(4)
    )
    .withColumn(
        "average_pickups_per_hour",
        F.round(
            F.col("total_pickups") /
            (F.col("hours_per_day") * days_in_month),
            2
        )
    )
    .withColumn(
        "demand_share_percent",
        F.round(
            F.col("total_pickups") * 100 / total_records,
            2
        )
    )
)

period_order = (
    F.when(F.col("pickup_time_period") == "Overnight", 1)
    .when(F.col("pickup_time_period") == "Morning", 2)
    .when(F.col("pickup_time_period") == "Midday", 3)
    .when(F.col("pickup_time_period") == "Evening", 4)
    .otherwise(5)
)

time_period_demand = (
    time_period_demand
    .orderBy(period_order)
)

time_period_demand.show(10, False)

period_output = os.path.join(
    output_dir,
    "time_period_demand.parquet"
)

time_period_demand.write.mode("errorifexists").parquet(
    period_output
)

# --------------------------------------------
# 8. Peak versus non-peak demand
# --------------------------------------------

print("\n6. PEAK VS NON-PEAK DEMAND")
print("--------------------------")

# Peak hours:
# 07:00-10:59 and 16:00-19:59
#
# Total peak hours per day = 8
# Total non-peak hours per day = 16

peak_demand = (
    df
    .groupBy("is_peak_period")
    .agg(
        F.count("*").alias("total_pickups")
    )
    .withColumn(
        "period_type",
        F.when(
            F.col("is_peak_period") == 1,
            "Peak"
        ).otherwise("Non-Peak")
    )
    .withColumn(
        "hours_per_day",
        F.when(
            F.col("is_peak_period") == 1,
            8
        ).otherwise(16)
    )
    .withColumn(
        "average_pickups_per_hour",
        F.round(
            F.col("total_pickups") /
            (F.col("hours_per_day") * days_in_month),
            2
        )
    )
    .withColumn(
        "demand_share_percent",
        F.round(
            F.col("total_pickups") * 100 / total_records,
            2
        )
    )
    .select(
        "period_type",
        "hours_per_day",
        "total_pickups",
        "average_pickups_per_hour",
        "demand_share_percent"
    )
    .orderBy("period_type")
)

peak_demand.show(10, False)

peak_output = os.path.join(
    output_dir,
    "peak_nonpeak_demand.parquet"
)

peak_demand.write.mode("errorifexists").parquet(
    peak_output
)

# --------------------------------------------
# 9. Identify busiest hour and date
# --------------------------------------------

print("\n7. HIGHEST-DEMAND PERIODS")
print("-------------------------")

busiest_hour = (
    hourly_demand
    .orderBy(F.desc("total_pickups"))
    .first()
)

busiest_day = (
    daily_demand
    .orderBy(F.desc("total_pickups"))
    .first()
)

if busiest_hour:
    print("Busiest hour:", busiest_hour["pickup_hour"])
    print("Total pickups:", busiest_hour["total_pickups"])

if busiest_day:
    print("Busiest date:", busiest_day["pickup_date"])
    print("Day:", busiest_day["day_name"])
    print("Total pickups:", busiest_day["total_pickups"])

# --------------------------------------------
# 10. Save CSV summaries
# --------------------------------------------

csv_outputs = [
    (hourly_demand, "hourly_demand_csv"),
    (daily_demand, "daily_demand_csv"),
    (weekday_demand, "weekday_demand_csv"),
    (weekend_comparison, "weekday_weekend_csv"),
    (time_period_demand, "time_period_demand_csv"),
    (peak_demand, "peak_nonpeak_demand_csv")
]

for result_df, folder_name in csv_outputs:

    csv_path = os.path.join(
        output_dir,
        folder_name
    )

    result_df.coalesce(1).write.mode(
        "errorifexists"
    ).option(
        "header", True
    ).csv(csv_path)

# --------------------------------------------
# 11. Final summary
# --------------------------------------------

print("\n========================================")
print("TEMPORAL DEMAND ANALYSIS COMPLETED")
print("================================")

print("Total records analysed:", total_records)

print("Hourly demand saved")
print("Daily demand saved")
print("Weekday demand saved")
print("Weekday-weekend comparison saved")
print("Time-period demand saved")
print("Peak-nonpeak comparison saved")

print("Output directory:", output_dir)

print("========================================")

spark.stop()
