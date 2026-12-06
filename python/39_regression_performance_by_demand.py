
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lit, avg, count, sqrt, pow, abs as spark_abs

# ============================================================
# URBANPULSE
# PHASE 6: REGRESSION PERFORMANCE BY DEMAND CATEGORY
# ============================================================

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Regression_Category_Analysis")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

LR_PATH = (
    "results/machine_learning/regression/"
    "linear_regression_clipped"
)

RF_PATH = (
    "results/machine_learning/regression/"
    "random_forest_regressor"
)

OUTPUT_BASE = (
    "results/machine_learning/regression/"
    "category_performance"
)

print("\n========== URBANPULSE ==========")
print("PHASE 6: REGRESSION PERFORMANCE BY DEMAND CATEGORY")
print("===================================================\n")


# ------------------------------------------------------------
# 1. LOAD PREDICTIONS
# ------------------------------------------------------------

lr = spark.read.parquet(LR_PATH).select(
    "pickup_date",
    "pickup_hour",
    "PULocationID",
    "label",
    col("prediction").alias("lr_prediction")
)

rf = spark.read.parquet(RF_PATH).select(
    "pickup_date",
    "pickup_hour",
    "PULocationID",
    "label",
    col("prediction").alias("rf_prediction")
)

print("1. PREDICTION DATASETS LOADED")
print("Linear Regression records:", lr.count())
print("Random Forest records:", rf.count())


# ------------------------------------------------------------
# 2. JOIN PREDICTIONS
# ------------------------------------------------------------

comparison = lr.join(
    rf,
    on=[
        "pickup_date",
        "pickup_hour",
        "PULocationID",
        "label"
    ],
    how="inner"
)

print("\n2. JOIN VALIDATION")
print("Matched prediction records:", comparison.count())


# ------------------------------------------------------------
# 3. ASSIGN DEMAND CATEGORY
# ------------------------------------------------------------

comparison = comparison.withColumn(
    "demand_level",
    when(col("label") <= 1, "Low")
    .when(col("label") <= 7, "Medium")
    .when(col("label") <= 66, "High")
    .otherwise("Very High")
)

print("\n3. DEMAND CATEGORY DISTRIBUTION")

comparison.groupBy("demand_level").agg(
    count("*").alias("records")
).orderBy("demand_level").show()


# ------------------------------------------------------------
# 4. CALCULATE MODEL ERRORS
# ------------------------------------------------------------

comparison = (
    comparison
    .withColumn(
        "lr_error",
        col("label") - col("lr_prediction")
    )
    .withColumn(
        "rf_error",
        col("label") - col("rf_prediction")
    )
    .withColumn(
        "lr_absolute_error",
        spark_abs(col("lr_error"))
    )
    .withColumn(
        "rf_absolute_error",
        spark_abs(col("rf_error"))
    )
    .withColumn(
        "lr_squared_error",
        pow(col("lr_error"), 2)
    )
    .withColumn(
        "rf_squared_error",
        pow(col("rf_error"), 2)
    )
)


# ------------------------------------------------------------
# 5. CATEGORY-WISE PERFORMANCE
# ------------------------------------------------------------

category_metrics = comparison.groupBy(
    "demand_level"
).agg(

    count("*").alias("records"),

    avg("label").alias("avg_actual_demand"),

    avg("lr_prediction").alias("lr_avg_prediction"),

    avg("rf_prediction").alias("rf_avg_prediction"),

    avg("lr_absolute_error").alias("lr_mae"),

    avg("rf_absolute_error").alias("rf_mae"),

    sqrt(avg("lr_squared_error")).alias("lr_rmse"),

    sqrt(avg("rf_squared_error")).alias("rf_rmse")

)

print("\n4. CATEGORY-WISE REGRESSION PERFORMANCE")

category_metrics.orderBy("demand_level").show(
    truncate=False
)


# ------------------------------------------------------------
# 6. ABSOLUTE ERROR COMPARISON
# ------------------------------------------------------------

print("\n5. MAE COMPARISON BY DEMAND CATEGORY")

category_metrics.select(
    "demand_level",
    "lr_mae",
    "rf_mae"
).orderBy("demand_level").show(truncate=False)


# ------------------------------------------------------------
# 7. SAVE CATEGORY RESULTS
# ------------------------------------------------------------

category_metrics.write.mode("overwrite").parquet(
    OUTPUT_BASE
)

print("\n6. RESULTS SAVED")
print(OUTPUT_BASE)


# ------------------------------------------------------------
# 8. FINAL SUMMARY
# ------------------------------------------------------------

print("\n7. MODEL WINNER BY DEMAND CATEGORY")

category_metrics.select(
    "demand_level",
    when(
        col("lr_mae") < col("rf_mae"),
        "Linear Regression"
    ).when(
        col("rf_mae") < col("lr_mae"),
        "Random Forest"
    ).otherwise(
        "Tie"
    ).alias("lower_mae_model")
).orderBy("demand_level").show(truncate=False)

print("\nREGRESSION CATEGORY ANALYSIS COMPLETED.")

spark.stop()
