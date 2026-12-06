
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, lit, abs as spark_abs,
    avg, count, sqrt, pow, sum as spark_sum
)

# ============================================================
# URBANPULSE
# PHASE 6: THREE-MODEL REGRESSION COMPARISON
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 6: THREE-MODEL REGRESSION COMPARISON")
print("============================================\n")

spark = (
    SparkSession.builder
    .appName("URBANPULSE_ThreeModelRegressionComparison")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

BASE = "results/machine_learning/regression"

# ------------------------------------------------------------
# 1. LOAD PREDICTIONS
# ------------------------------------------------------------

print("1. LOADING PREDICTIONS")

lr = spark.read.parquet(f"{BASE}/linear_regression_clipped")
rf = spark.read.parquet(f"{BASE}/random_forest_regressor")
gbt = spark.read.parquet(f"{BASE}/gbt_regressor")

print("LR records:", lr.count())
print("RF records:", rf.count())
print("GBT records:", gbt.count())

# ------------------------------------------------------------
# 2. JOIN ALL MODELS
# ------------------------------------------------------------

print("\n2. JOINING MODEL PREDICTIONS")

lr = lr.select(
    "pickup_date", "pickup_hour", "PULocationID", "label",
    col("prediction").alias("lr_prediction")
)

rf = rf.select(
    "pickup_date", "pickup_hour", "PULocationID", "label",
    col("prediction").alias("rf_prediction")
)

gbt = gbt.select(
    "pickup_date", "pickup_hour", "PULocationID", "label",
    col("prediction").alias("gbt_prediction")
)

comparison = (
    lr.join(
        rf,
        ["pickup_date", "pickup_hour", "PULocationID", "label"]
    )
    .join(
        gbt,
        ["pickup_date", "pickup_hour", "PULocationID", "label"]
    )
)

matched = comparison.count()

print("Matched records:", matched)

# ------------------------------------------------------------
# 3. CLIP GBT AND ASSIGN DEMAND CATEGORY
# ------------------------------------------------------------

print("\n3. PREPARING PREDICTIONS")

comparison = comparison.withColumn(
    "gbt_clipped_prediction",
    when(col("gbt_prediction") < 0, 0)
    .otherwise(col("gbt_prediction"))
)

comparison = comparison.withColumn(
    "demand_level",
    when(col("label") <= 1, "Low")
    .when(col("label") <= 7, "Medium")
    .when(col("label") <= 66, "High")
    .otherwise("Very High")
)

# ------------------------------------------------------------
# 4. CALCULATE ERRORS
# ------------------------------------------------------------

print("\n4. CALCULATING MODEL ERRORS")

comparison = (
    comparison
    .withColumn("lr_error", col("label") - col("lr_prediction"))
    .withColumn("rf_error", col("label") - col("rf_prediction"))
    .withColumn("gbt_error", col("label") - col("gbt_prediction"))
    .withColumn(
        "gbt_clipped_error",
        col("label") - col("gbt_clipped_prediction")
    )
)

# ------------------------------------------------------------
# 5. CATEGORY-WISE PERFORMANCE
# ------------------------------------------------------------

print("\n5. CATEGORY-WISE PERFORMANCE")

category_results = (
    comparison.groupBy("demand_level")
    .agg(
        count("*").alias("records"),

        avg("label").alias("avg_actual"),

        avg(spark_abs(col("lr_error"))).alias("lr_mae"),
        sqrt(avg(pow(col("lr_error"), 2))).alias("lr_rmse"),

        avg(spark_abs(col("rf_error"))).alias("rf_mae"),
        sqrt(avg(pow(col("rf_error"), 2))).alias("rf_rmse"),

        avg(spark_abs(col("gbt_error"))).alias("gbt_mae"),
        sqrt(avg(pow(col("gbt_error"), 2))).alias("gbt_rmse"),

        avg(spark_abs(col("gbt_clipped_error")))
        .alias("gbt_clipped_mae"),

        sqrt(avg(pow(col("gbt_clipped_error"), 2)))
        .alias("gbt_clipped_rmse")
    )
    .orderBy(
        when(col("demand_level") == "Low", 1)
        .when(col("demand_level") == "Medium", 2)
        .when(col("demand_level") == "High", 3)
        .otherwise(4)
    )
)

category_results.show(20, truncate=False)

# ------------------------------------------------------------
# 6. OVERALL PERFORMANCE
# ------------------------------------------------------------

print("\n6. OVERALL MODEL PERFORMANCE")

overall = comparison.agg(
    count("*").alias("records"),

    avg(spark_abs(col("lr_error"))).alias("lr_mae"),
    sqrt(avg(pow(col("lr_error"), 2))).alias("lr_rmse"),

    avg(spark_abs(col("rf_error"))).alias("rf_mae"),
    sqrt(avg(pow(col("rf_error"), 2))).alias("rf_rmse"),

    avg(spark_abs(col("gbt_error"))).alias("gbt_mae"),
    sqrt(avg(pow(col("gbt_error"), 2))).alias("gbt_rmse"),

    avg(spark_abs(col("gbt_clipped_error")))
    .alias("gbt_clipped_mae"),

    sqrt(avg(pow(col("gbt_clipped_error"), 2)))
    .alias("gbt_clipped_rmse")
)

overall.show(truncate=False)

# ------------------------------------------------------------
# 7. SAVE RESULTS
# ------------------------------------------------------------

print("\n7. SAVING COMPARISON RESULTS")

OUTPUT = "results/machine_learning/regression/three_model_comparison"

category_results.write.mode("overwrite").parquet(
    f"{OUTPUT}/category_performance"
)

overall.write.mode("overwrite").parquet(
    f"{OUTPUT}/overall_performance"
)

comparison.write.mode("overwrite").parquet(
    f"{OUTPUT}/prediction_comparison"
)

print("Saved:", OUTPUT)

print("\nTHREE-MODEL REGRESSION COMPARISON COMPLETED.")

spark.stop()
