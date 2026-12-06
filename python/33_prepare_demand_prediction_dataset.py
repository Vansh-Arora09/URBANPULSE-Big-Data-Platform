
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# ============================================================
# URBANPULSE
# PHASE 6: ZONE-HOURLY DEMAND DATASET PREPARATION
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 6: DEMAND DATASET PREPARATION")
print("====================================\n")


# ------------------------------------------------------------
# 1. SPARK SESSION
# ------------------------------------------------------------

spark = (
    SparkSession.builder
    .appName("UrbanPulse-Demand-Dataset-Preparation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ------------------------------------------------------------
# 2. PATHS
# ------------------------------------------------------------

input_path = (
    "dataset/processed/final_features/"
    "pickup_demand_final_features.parquet"
)

output_path = (
    "dataset/processed/demand_prediction/"
    "zone_hourly_demand"
)


# ------------------------------------------------------------
# 3. LOAD SOURCE DATA
# ------------------------------------------------------------

print("1. LOADING ENGINEERED PICKUP DATA")

source = spark.read.parquet(input_path)

print("Source records:", source.count())


# ------------------------------------------------------------
# 4. EXTRACT VALID PICKUP ZONES
# ------------------------------------------------------------

print("\n2. PREPARING TAXI ZONE DIMENSION")

zones = (
    source
    .filter(
        F.col("PULocationID").between(1, 265)
        & F.col("pickup_zone").isNotNull()
        & F.col("pickup_borough").isNotNull()
    )
    .select(
        "PULocationID",
        "pickup_zone",
        "pickup_borough"
    )
    .dropDuplicates(["PULocationID"])
)

zone_count = zones.count()

print("Valid pickup zones:", zone_count)


# ------------------------------------------------------------
# 5. GENERATE COMPLETE DATE-HOUR GRID
# ------------------------------------------------------------

print("\n3. GENERATING DATE-HOUR GRID")

date_range = (
    source
    .agg(
        F.min("pickup_date").alias("min_date"),
        F.max("pickup_date").alias("max_date")
    )
)

dates = (
    date_range
    .select(
        F.explode(
            F.sequence(
                "min_date",
                "max_date",
                F.expr("INTERVAL 1 DAY")
            )
        ).alias("pickup_date")
    )
)

hours = (
    spark.range(24)
    .select(
        F.col("id").cast("int").alias("pickup_hour")
    )
)

calendar = dates.crossJoin(hours)

print("Date-hour combinations:", calendar.count())


# ------------------------------------------------------------
# 6. AGGREGATE ACTUAL PICKUP DEMAND
# ------------------------------------------------------------

print("\n4. AGGREGATING ACTUAL PICKUP DEMAND")

valid_trips = source.filter(
    F.col("PULocationID").between(1, 265)
    & F.col("pickup_date").isNotNull()
    & F.col("pickup_hour").isNotNull()
)

actual_demand = (
    valid_trips
    .groupBy(
        "pickup_date",
        "pickup_hour",
        "PULocationID"
    )
    .agg(
        F.count("*").alias("pickup_count")
    )
)

print("Non-zero zone-hour combinations:", actual_demand.count())


# ------------------------------------------------------------
# 7. CREATE COMPLETE ZONE-HOUR DATASET
# ------------------------------------------------------------

print("\n5. CREATING COMPLETE ZONE-HOUR PANEL")

zone_hour_grid = (
    calendar
    .crossJoin(zones)
)

demand = (
    zone_hour_grid
    .join(
        actual_demand,
        on=[
            "pickup_date",
            "pickup_hour",
            "PULocationID"
        ],
        how="left"
    )
    .fillna({
        "pickup_count": 0
    })
)


# ------------------------------------------------------------
# 8. CREATE CALENDAR FEATURES
# ------------------------------------------------------------

print("\n6. ENGINEERING CALENDAR FEATURES")

demand = (
    demand

    .withColumn(
        "pickup_day",
        F.dayofmonth("pickup_date")
    )

    .withColumn(
        "pickup_month",
        F.month("pickup_date")
    )

    .withColumn(
        "pickup_day_of_week",
        F.dayofweek("pickup_date")
    )

    .withColumn(
        "is_weekend",
        F.when(
            F.dayofweek("pickup_date").isin(1, 7),
            1
        ).otherwise(0)
    )
)


# ------------------------------------------------------------
# 9. CREATE HISTORICAL DEMAND FEATURES
# ------------------------------------------------------------

print("\n7. CREATING LAG FEATURES")

window_spec = (
    Window
    .partitionBy("PULocationID")
    .orderBy(
        "pickup_date",
        "pickup_hour"
    )
)

demand = (
    demand

    .withColumn(
        "previous_hour_demand",
        F.lag("pickup_count", 1).over(window_spec)
    )

    .withColumn(
        "previous_day_demand",
        F.lag("pickup_count", 24).over(window_spec)
    )
)


# ------------------------------------------------------------
# 10. SELECT MODELING COLUMNS
# ------------------------------------------------------------

demand = demand.select(
    "pickup_date",
    "pickup_hour",
    "PULocationID",
    "pickup_zone",
    "pickup_borough",
    "pickup_day",
    "pickup_month",
    "pickup_day_of_week",
    "is_weekend",
    "previous_hour_demand",
    "previous_day_demand",
    "pickup_count"
)


# ------------------------------------------------------------
# 11. VALIDATE DATASET
# ------------------------------------------------------------

print("\n8. VALIDATING PREPARED DATASET")

total_records = demand.count()

expected_records = (
    zone_count * calendar.count()
)

print("Expected records:", expected_records)
print("Actual records:", total_records)

print(
    "Record-count validation:",
    "PASS" if total_records == expected_records else "FAIL"
)

print(
    "Null target records:",
    demand.filter(
        F.col("pickup_count").isNull()
    ).count()
)

print(
    "Zero-demand records:",
    demand.filter(
        F.col("pickup_count") == 0
    ).count()
)

print(
    "Duplicate zone-hour records:",
    total_records - demand.select(
        "pickup_date",
        "pickup_hour",
        "PULocationID"
    ).distinct().count()
)

print("\nDemand distribution:")

demand.select("pickup_count").summary(
    "count",
    "mean",
    "stddev",
    "min",
    "25%",
    "50%",
    "75%",
    "max"
).show()


# ------------------------------------------------------------
# 12. SAVE DATASET
# ------------------------------------------------------------

print("\n9. SAVING PREPARED DATASET")

demand.write.mode("overwrite").parquet(
    output_path
)

print("Saved:", output_path)


# ------------------------------------------------------------
# 13. FINAL VALIDATION
# ------------------------------------------------------------

saved = spark.read.parquet(output_path)

final_checks = {
    "Expected zone-hour record count":
        saved.count() == expected_records,

    "No null demand targets":
        saved.filter(
            F.col("pickup_count").isNull()
        ).count() == 0,

    "No duplicate zone-hour records":
        saved.count() == saved.select(
            "pickup_date",
            "pickup_hour",
            "PULocationID"
        ).distinct().count(),

    "Historical demand features created":
        "previous_hour_demand" in saved.columns
        and "previous_day_demand" in saved.columns,

    "Dataset saved successfully":
        saved.count() > 0
}

print("\n========== FINAL VALIDATION ==========")

for name, passed in final_checks.items():
    print(
        name + ":",
        "PASS" if passed else "FAIL"
    )

print(
    f"\nFINAL RESULT: "
    f"{sum(final_checks.values())}/{len(final_checks)} CHECKS PASSED"
)

spark.stop()

print("\nDEMAND DATASET PREPARATION COMPLETED.")
