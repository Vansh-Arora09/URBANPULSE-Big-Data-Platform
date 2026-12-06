
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ============================================================
# URBANPULSE
# PHASE 3: TRIP-BASED FEATURE ENGINEERING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "dataset" / "processed" /
    "trip_duration_final.parquet"
)

OUTPUT_PATH = (
    BASE_DIR / "dataset" / "processed" /
    "trip_features.parquet"
)


spark = (
    SparkSession.builder
    .appName("URBANPULSE_Trip_Feature_Engineering")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("\n========== URBANPULSE ==========")
print("PHASE 3: TRIP-BASED FEATURE ENGINEERING")
print("================================\n")


# ------------------------------------------------------------
# 1. LOAD THE TRIP DURATION DATASET
# ------------------------------------------------------------

df = spark.read.parquet(str(INPUT_PATH))

print("1. INPUT DATASET")
print("----------------")
print("Total records:", df.count())


# ------------------------------------------------------------
# 2. CALCULATE DURATION IN MINUTES
# ------------------------------------------------------------

df = df.withColumn(
    "trip_duration_minutes",
    F.col("trip_duration_seconds") / 60.0
)


# ------------------------------------------------------------
# 3. CALCULATE AVERAGE TRIP SPEED
# ------------------------------------------------------------

df = df.withColumn(
    "average_speed_mph",
    F.when(
        F.col("trip_duration_seconds") > 0,
        F.col("trip_distance") /
        (F.col("trip_duration_seconds") / 3600.0)
    )
)


# ------------------------------------------------------------
# 4. CLASSIFY TRIP DISTANCES
# ------------------------------------------------------------

df = df.withColumn(
    "distance_category",

    F.when(
        F.col("trip_distance") <= 2,
        "Short"
    )

    .when(
        F.col("trip_distance") <= 5,
        "Medium"
    )

    .when(
        F.col("trip_distance") <= 15,
        "Long"
    )

    .otherwise("Very Long")
)


# ------------------------------------------------------------
# 5. CLASSIFY TRIP DURATIONS
# ------------------------------------------------------------

df = df.withColumn(
    "duration_category",

    F.when(
        F.col("trip_duration_minutes") <= 10,
        "Quick"
    )

    .when(
        F.col("trip_duration_minutes") <= 30,
        "Short"
    )

    .when(
        F.col("trip_duration_minutes") <= 60,
        "Medium"
    )

    .otherwise("Long")
)


# ------------------------------------------------------------
# 6. ADD A SPEED ANOMALY FLAG
# ------------------------------------------------------------

df = df.withColumn(
    "flag_speed_over_100_mph",
    F.when(
        F.col("average_speed_mph") > 100,
        1
    ).otherwise(0)
)


# ------------------------------------------------------------
# 7. DISPLAY SAMPLE RECORDS
# ------------------------------------------------------------

print("\n2. SAMPLE TRIP FEATURES")
print("-----------------------")

df.select(
    "trip_distance",
    "trip_duration_seconds",
    "trip_duration_minutes",
    "average_speed_mph",
    "distance_category",
    "duration_category",
    "flag_speed_over_100_mph"
).show(10, False)


# ------------------------------------------------------------
# 8. ANALYSE DISTANCE CATEGORIES
# ------------------------------------------------------------

print("\n3. DISTANCE CATEGORY DISTRIBUTION")
print("---------------------------------")

df.groupBy(
    "distance_category"
).count().orderBy("distance_category").show()


# ------------------------------------------------------------
# 9. ANALYSE DURATION CATEGORIES
# ------------------------------------------------------------

print("\n4. DURATION CATEGORY DISTRIBUTION")
print("---------------------------------")

df.groupBy(
    "duration_category"
).count().orderBy("duration_category").show()


# ------------------------------------------------------------
# 10. ANALYSE SPEED ANOMALIES
# ------------------------------------------------------------

print("\n5. SPEED ANOMALY SUMMARY")
print("------------------------")

df.groupBy(
    "flag_speed_over_100_mph"
).count().orderBy("flag_speed_over_100_mph").show()


# ------------------------------------------------------------
# 11. SAVE THE FEATURE-ENGINEERED DATASET
# ------------------------------------------------------------

print("\n6. SAVING TRIP FEATURE DATASET")
print("------------------------------")

df.write.mode("errorifexists").parquet(
    str(OUTPUT_PATH)
)

print("Saved:", OUTPUT_PATH.name)
print("Feature-engineered records:", df.count())
print("Total columns:", len(df.columns))


print("\n================================")
print("TRIP FEATURE ENGINEERING COMPLETED")
print("================================\n")

spark.stop()
