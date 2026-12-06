
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit, greatest, sum as spark_sum

from pyspark.ml.evaluation import RegressionEvaluator

# ============================================================
# URBANPULSE
# PHASE 6: REGRESSION MODEL DIAGNOSTICS
# ============================================================

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Regression_Diagnostics")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

TEST_PATH = (
    "dataset/processed/demand_prediction/model_datasets/testing"
)

LR_PATH = (
    "results/machine_learning/regression/linear_regression"
)

RF_PATH = (
    "results/machine_learning/regression/random_forest_regressor"
)

print("\n========== URBANPULSE ==========")
print("PHASE 6: REGRESSION MODEL DIAGNOSTICS")
print("======================================\n")

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

testing = spark.read.parquet(TEST_PATH)

lr = spark.read.parquet(LR_PATH)
rf = spark.read.parquet(RF_PATH)

print("1. DATASETS LOADED")
print("Testing records:", testing.count())
print("Linear Regression predictions:", lr.count())
print("Random Forest predictions:", rf.count())

# ------------------------------------------------------------
# 2. EVALUATION FUNCTIONS
# ------------------------------------------------------------


def calculate_metrics(data, prediction_col):

    results = {}

    for metric in ["rmse", "mae", "r2"]:

        evaluator = RegressionEvaluator(
            labelCol="label",
            predictionCol=prediction_col,
            metricName=metric
        )

        results[metric] = evaluator.evaluate(data)

    return results


# ------------------------------------------------------------
# 3. LINEAR REGRESSION NEGATIVE PREDICTIONS
# ------------------------------------------------------------

negative_count = lr.filter(
    col("prediction") < 0
).count()

total_lr = lr.count()

print("\n2. LINEAR REGRESSION NEGATIVE PREDICTIONS")
print("Negative predictions:", negative_count)
print("Total predictions:", total_lr)
print(
    "Negative prediction percentage:",
    round((negative_count / total_lr) * 100, 4)
)

# ------------------------------------------------------------
# 4. CLIP NEGATIVE LINEAR REGRESSION PREDICTIONS
# ------------------------------------------------------------

lr_clipped = lr.withColumn(
    "clipped_prediction",
    greatest(col("prediction"), lit(0.0))
)

lr_raw_metrics = calculate_metrics(lr, "prediction")

lr_clipped_metrics = calculate_metrics(
    lr_clipped,
    "clipped_prediction"
)

print("\n3. LINEAR REGRESSION METRICS")

print("Raw predictions:")
for metric, value in lr_raw_metrics.items():
    print(metric.upper(), ":", value)

print("\nAfter clipping negative predictions:")
for metric, value in lr_clipped_metrics.items():
    print(metric.upper(), ":", value)

# ------------------------------------------------------------
# 5. RANDOM FOREST METRICS
# ------------------------------------------------------------

rf_metrics = calculate_metrics(rf, "prediction")

print("\n4. RANDOM FOREST METRICS")

for metric, value in rf_metrics.items():
    print(metric.upper(), ":", value)


# ------------------------------------------------------------
# 6. PREVIOUS-HOUR BASELINE
# ------------------------------------------------------------

baseline = testing.withColumn(
    "label",
    col("pickup_count").cast("double")
).withColumn(
    "baseline_prediction",
    col("previous_hour_demand").cast("double")
)

baseline_metrics = calculate_metrics(
    baseline,
    "baseline_prediction"
)

print("\n5. PREVIOUS-HOUR BASELINE METRICS")

for metric, value in baseline_metrics.items():
    print(metric.upper(), ":", value)

# ------------------------------------------------------------
# 7. FINAL COMPARISON
# ------------------------------------------------------------

print("\n6. FINAL REGRESSION COMPARISON")
print("=" * 78)

models = [
    ("Linear Regression - Raw", lr_raw_metrics),
    ("Linear Regression - Clipped", lr_clipped_metrics),
    ("Random Forest Regressor", rf_metrics),
    ("Previous Hour Baseline", baseline_metrics)
]

print(
    "{:<32} {:>12} {:>12} {:>12}".format(
        "MODEL", "RMSE", "MAE", "R2"
    )
)

for name, metrics in models:

    print(
        "{:<32} {:>12.4f} {:>12.4f} {:>12.4f}".format(
            name,
            metrics["rmse"],
            metrics["mae"],
            metrics["r2"]
        )
    )

# ------------------------------------------------------------
# 8. SAVE CLIPPED LINEAR REGRESSION PREDICTIONS
# ------------------------------------------------------------

CLIPPED_PATH = (
    "results/machine_learning/regression/"
    "linear_regression_clipped"
)

lr_clipped.select(
    "pickup_date",
    "pickup_hour",
    "PULocationID",
    "label",
    col("clipped_prediction").alias("prediction")
).write.mode("overwrite").parquet(CLIPPED_PATH)

print("\n7. CLIPPED PREDICTIONS SAVED")
print(CLIPPED_PATH)

print("\nREGRESSION DIAGNOSTICS COMPLETED.")

spark.stop()
