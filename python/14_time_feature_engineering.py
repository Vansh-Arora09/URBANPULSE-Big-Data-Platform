
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ============================================================
# URBANPULSE
# PHASE 3: TIME-BASED FEATURE ENGINEERING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "dataset" / "processed" /
    "pickup_demand_final.parquet"
)

OUTPUT_PATH = (
    BASE_DIR / "dataset" / "processed" /
    "pickup_demand_features.parquet"
)


spark = (
    SparkSession.builder
    .appName("URBANPULSE_Time_Feature_Engineering")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("\n========== URBANPULSE ==========")
print("PHASE 3: TIME-BASED FEATURE ENGINEERING")
print("================================\n")


# ------------------------------------------------------------
# 1. LOAD PICKUP DEMAND DATASET
# ------------------------------------------------------------

df = spark.read.parquet(str(INPUT_PATH))

print("1. INPUT DATASET")
print("----------------")
print("Total records:", df.count())


# ------------------------------------------------------------
# 2. EXTRACT DATE AND TIME FEATURES
# ------------------------------------------------------------

df = df.withColumn(
    "pickup_date",
    F.to_date("tpep_pickup_datetime")
)

df = df.withColumn(
    "pickup_hour",
    F.hour("tpep_pickup_datetime")
)

df = df.withColumn(
    "pickup_day",
    F.dayofmonth("tpep_pickup_datetime")
)

df = df.withColumn(
    "pickup_month",
    F.month("tpep_pickup_datetime")
)

df = df.withColumn(
    "pickup_year",
    F.year("tpep_pickup_datetime")
)

df = df.withColumn(
    "pickup_day_of_week",
    F.dayofweek("tpep_pickup_datetime")
)

df = df.withColumn(
    "pickup_day_name",
    F.date_format("tpep_pickup_datetime", "EEEE")
)


# ------------------------------------------------------------
# 3. IDENTIFY WEEKENDS
# ------------------------------------------------------------

# Spark dayofweek:
# Sunday = 1
# Monday = 2
# ...
# Saturday = 7

df = df.withColumn(
    "is_weekend",
    F.when(
        F.col("pickup_day_of_week").isin(1, 7),
        1
    ).otherwise(0)
)


# ------------------------------------------------------------
# 4. CLASSIFY PICKUP TIME PERIODS
# ------------------------------------------------------------

df = df.withColumn(
    "pickup_time_period",

    F.when(
        F.col("pickup_hour").between(0, 5),
        "Overnight"
    )

    .when(
        F.col("pickup_hour").between(6, 9),
        "Morning"
    )

    .when(
        F.col("pickup_hour").between(10, 15),
        "Midday"
    )

    .when(
        F.col("pickup_hour").between(16, 19),
        "Evening"
    )

    .otherwise("Night")
)


# ------------------------------------------------------------
# 5. IDENTIFY PEAK COMMUTING PERIODS
# ------------------------------------------------------------

# These are broad time windows selected for analysis.
# They are not yet claims about actual demand peaks.

df = df.withColumn(
    "is_peak_period",
    F.when(
        F.col("pickup_hour").between(7, 10) |
        F.col("pickup_hour").between(16, 19),
        1
    ).otherwise(0)
)


# ------------------------------------------------------------
# 6. DISPLAY FEATURE-ENGINEERED DATA
# ------------------------------------------------------------

print("\n2. SAMPLE FEATURE-ENGINEERED RECORDS")
print("------------------------------------")

df.select(
    "tpep_pickup_datetime",
    "pickup_date",
    "pickup_hour",
    "pickup_day",
    "pickup_month",
    "pickup_year",
    "pickup_day_name",
    "is_weekend",
    "pickup_time_period",
    "is_peak_period"
).show(10, False)


# ------------------------------------------------------------
# 7. ANALYSE HOURLY PICKUP DISTRIBUTION
# ------------------------------------------------------------

print("\n3. HOURLY PICKUP DISTRIBUTION")
print("-----------------------------")

df.groupBy("pickup_hour") \
    .count() \
    .orderBy("pickup_hour") \
    .show(24, False)


# ------------------------------------------------------------
# 8. ANALYSE WEEKDAY AND WEEKEND DISTRIBUTION
# ------------------------------------------------------------

print("\n4. WEEKDAY AND WEEKEND DISTRIBUTION")
print("-----------------------------------")

df.groupBy(
    "is_weekend"
).count().orderBy("is_weekend").show()


# ------------------------------------------------------------
# 9. ANALYSE PICKUP TIME PERIODS
# ------------------------------------------------------------

print("\n5. PICKUP TIME PERIOD DISTRIBUTION")
print("----------------------------------")

df.groupBy(
    "pickup_time_period"
).count().orderBy("pickup_time_period").show()


# ------------------------------------------------------------
# 10. SAVE FEATURE-ENGINEERED DATASET
# ------------------------------------------------------------

print("\n6. SAVING FEATURE-ENGINEERED DATASET")
print("------------------------------------")

df.write.mode("errorifexists").parquet(
    str(OUTPUT_PATH)
)

print("Saved:", OUTPUT_PATH.name)
print("Feature-engineered records:", df.count())
print("Total columns:", len(df.columns))


print("\n================================")
print("TIME FEATURE ENGINEERING COMPLETED")
print("================================\n")

spark.stop()
