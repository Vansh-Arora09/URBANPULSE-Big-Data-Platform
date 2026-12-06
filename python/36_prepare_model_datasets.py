
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lit, count

# ============================================================
# URBANPULSE
# PHASE 6: MODEL DATASET PREPARATION
# ============================================================

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Model_Dataset_Preparation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

INPUT_PATH = "dataset/processed/demand_prediction/zone_hourly_demand"

OUTPUT_BASE = "dataset/processed/demand_prediction/model_datasets"

TRAIN_PATH = OUTPUT_BASE + "/training"
TEST_PATH = OUTPUT_BASE + "/testing"

SPLIT_DATE = "2026-09-24"

FEATURE_COLUMNS = [
    "pickup_hour",
    "PULocationID",
    "pickup_day_of_week",
    "is_weekend",
    "previous_hour_demand",
    "previous_day_demand"
]

print("\n========== URBANPULSE ==========")
print("PHASE 6: MODEL DATASET PREPARATION")
print("================================\n")

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

df = spark.read.parquet(INPUT_PATH)

print("1. SOURCE DATA LOADED")
print("Total records:", df.count())

# ------------------------------------------------------------
# 2. REMOVE RECORDS WITHOUT HISTORICAL FEATURES
# ------------------------------------------------------------

df = df.filter(
    col("previous_hour_demand").isNotNull() &
    col("previous_day_demand").isNotNull()
)

print("\n2. RECORDS AFTER HISTORICAL FEATURE FILTERING")
print("Valid records:", df.count())

# ------------------------------------------------------------
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# ------------------------------------------------------------

training = df.filter(
    col("pickup_date") <= lit(SPLIT_DATE)
)

testing = df.filter(
    col("pickup_date") > lit(SPLIT_DATE)
)

print("\n3. CHRONOLOGICAL SPLIT")
print("Training records:", training.count())
print("Testing records:", testing.count())

# ------------------------------------------------------------
# 4. DERIVE CLASSIFICATION THRESHOLDS
#    TRAINING DATA ONLY
# ------------------------------------------------------------

quantiles = training.approxQuantile(
    "pickup_count",
    [0.50, 0.75, 0.90],
    0.001
)

q50, q75, q90 = quantiles

print("\n4. TRAINING-ONLY CLASSIFICATION THRESHOLDS")
print("Low:       0 to", q50)
print("Medium:    Above", q50, "to", q75)
print("High:      Above", q75, "to", q90)
print("Very High: Above", q90)

# ------------------------------------------------------------
# 5. CREATE DEMAND CLASS LABEL
# ------------------------------------------------------------

def add_demand_level(data):
    return data.withColumn(
        "demand_level",
        when(col("pickup_count") <= lit(q50), "Low")
        .when(col("pickup_count") <= lit(q75), "Medium")
        .when(col("pickup_count") <= lit(q90), "High")
        .otherwise("Very High")
    )

training = add_demand_level(training)
testing = add_demand_level(testing)

# ------------------------------------------------------------
# 6. SELECT MODEL-READY COLUMNS
# ------------------------------------------------------------

selected_columns = (
    ["pickup_date"] +
    FEATURE_COLUMNS +
    ["pickup_count", "demand_level"]
)

training = training.select(*selected_columns)
testing = testing.select(*selected_columns)

# ------------------------------------------------------------
# 7. VALIDATE NULL VALUES
# ------------------------------------------------------------

print("\n5. NULL VALUE VALIDATION")

for column in FEATURE_COLUMNS + ["pickup_count", "demand_level"]:
    train_nulls = training.filter(
        col(column).isNull()
    ).count()

    test_nulls = testing.filter(
        col(column).isNull()
    ).count()

    print(
        f"{column}: "
        f"Training={train_nulls}, Testing={test_nulls}"
    )

# ------------------------------------------------------------
# 8. REGRESSION TARGET DISTRIBUTION
# ------------------------------------------------------------

print("\n6. REGRESSION TARGET SUMMARY")

training.select("pickup_count").describe().show()

# ------------------------------------------------------------
# 9. CLASSIFICATION DISTRIBUTION
# ------------------------------------------------------------

print("\n7. TRAINING CLASS DISTRIBUTION")

training.groupBy("demand_level").agg(
    count("*").alias("records")
).orderBy("demand_level").show()

print("\n8. TESTING CLASS DISTRIBUTION")

testing.groupBy("demand_level").agg(
    count("*").alias("records")
).orderBy("demand_level").show()

# ------------------------------------------------------------
# 10. SAVE MODEL DATASETS
# ------------------------------------------------------------

training.write.mode("overwrite").parquet(TRAIN_PATH)
testing.write.mode("overwrite").parquet(TEST_PATH)

print("\n9. DATASETS SAVED")
print("Training:", TRAIN_PATH)
print("Testing:", TEST_PATH)

# ------------------------------------------------------------
# 11. FINAL VALIDATION
# ------------------------------------------------------------

saved_training = spark.read.parquet(TRAIN_PATH)
saved_testing = spark.read.parquet(TEST_PATH)

print("\n10. FINAL VALIDATION")

print("Saved training records:", saved_training.count())
print("Saved testing records:", saved_testing.count())

print(
    "Training feature count:",
    len(FEATURE_COLUMNS)
)

print(
    "Total training + testing:",
    saved_training.count() + saved_testing.count()
)

print("\nMODEL DATASET PREPARATION COMPLETED.")

spark.stop()
