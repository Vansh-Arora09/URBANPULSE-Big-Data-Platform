
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("UrbanPulse-Demand-Distribution-Analysis")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

path = (
    "dataset/processed/demand_prediction/"
    "zone_hourly_demand"
)

df = spark.read.parquet(path)

print("\n========== URBANPULSE ==========")
print("PHASE 6: DEMAND DISTRIBUTION ANALYSIS")
print("========================================\n")

# Remove first day because lag features are unavailable.

df = df.filter(
    F.col("previous_hour_demand").isNotNull()
    & F.col("previous_day_demand").isNotNull()
)

# Chronological split.

training = df.filter(
    F.col("pickup_date") <= F.lit("2026-09-24")
)

testing = df.filter(
    F.col("pickup_date") > F.lit("2026-09-24")
)

print("1. CHRONOLOGICAL DATA SPLIT")

print("Training records:", training.count())
print("Testing records:", testing.count())

print("\n2. TRAINING DATE RANGE")

training.select(
    F.min("pickup_date").alias("start_date"),
    F.max("pickup_date").alias("end_date")
).show()

print("\n3. TESTING DATE RANGE")

testing.select(
    F.min("pickup_date").alias("start_date"),
    F.max("pickup_date").alias("end_date")
).show()

# Demand distribution in training data only.

print("\n4. TRAINING DEMAND QUANTILES")

quantiles = training.approxQuantile(
    "pickup_count",
    [0.25, 0.50, 0.75, 0.90, 0.95],
    0.001
)

print("25th percentile:", quantiles[0])
print("50th percentile:", quantiles[1])
print("75th percentile:", quantiles[2])
print("90th percentile:", quantiles[3])
print("95th percentile:", quantiles[4])

# Demand classification thresholds.

q50 = quantiles[1]
q75 = quantiles[2]
q90 = quantiles[3]

print("\n5. PROPOSED CLASSIFICATION THRESHOLDS")

print("LOW: 0 to", q50)
print("MEDIUM:", q50 + 1, "to", q75)
print("HIGH:", q75 + 1, "to", q90)
print("VERY HIGH: Above", q90)

def assign_demand_class():
    return (
        F.when(
            F.col("pickup_count") <= q50,
            "Low"
        )
        .when(
            F.col("pickup_count") <= q75,
            "Medium"
        )
        .when(
            F.col("pickup_count") <= q90,
            "High"
        )
        .otherwise("Very High")
    )

training_classified = training.withColumn(
    "demand_level",
    assign_demand_class()
)

testing_classified = testing.withColumn(
    "demand_level",
    assign_demand_class()
)

print("\n6. TRAINING CLASS DISTRIBUTION")

training_classified.groupBy(
    "demand_level"
).count().orderBy(
    F.when(F.col("demand_level") == "Low", 1)
    .when(F.col("demand_level") == "Medium", 2)
    .when(F.col("demand_level") == "High", 3)
    .otherwise(4)
).show()

print("\n7. TESTING CLASS DISTRIBUTION")

testing_classified.groupBy(
    "demand_level"
).count().orderBy(
    F.when(F.col("demand_level") == "Low", 1)
    .when(F.col("demand_level") == "Medium", 2)
    .when(F.col("demand_level") == "High", 3)
    .otherwise(4)
).show()

print("\n8. NULL FEATURE CHECK")

for column in [
    "pickup_count",
    "pickup_hour",
    "PULocationID",
    "previous_hour_demand",
    "previous_day_demand"
]:
    print(
        column,
        training.filter(
            F.col(column).isNull()
        ).count()
    )

print("\nDEMAND DISTRIBUTION ANALYSIS COMPLETED.")

spark.stop()