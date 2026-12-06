
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, avg, count, abs as spark_abs, pow, sqrt
)
from pyspark.ml.evaluation import RegressionEvaluator

# ============================================================
# URBANPULSE
# PHASE 6: FINAL REGRESSION LEADERBOARD
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 6: FINAL REGRESSION LEADERBOARD")
print("=======================================\n")

spark = (
    SparkSession.builder
    .appName("URBANPULSE_FinalRegressionLeaderboard")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

BASE = "results/machine_learning/regression"

# ------------------------------------------------------------
# 1. LOAD PREDICTIONS
# ------------------------------------------------------------

print("1. LOADING FOUR MODEL PREDICTIONS")

paths = {
    "lr": f"{BASE}/linear_regression_clipped",
    "rf": f"{BASE}/random_forest_regressor",
    "gbt": f"{BASE}/gbt_regressor",
    "poisson": f"{BASE}/poisson_regression"
}

frames = {}

for name, path in paths.items():
    frames[name] = spark.read.parquet(path)

    print(name, "records:", frames[name].count())

# ------------------------------------------------------------
# 2. JOIN DATASETS
# ------------------------------------------------------------

print("\n2. JOINING PREDICTIONS")

comparison = None

for name, df in frames.items():

    selected = df.select(
        "pickup_date",
        "pickup_hour",
        "PULocationID",
        "label",
        col("prediction").alias(f"{name}_raw")
    )

    if name in ["lr", "gbt"]:
        selected = selected.withColumn(
            f"{name}_prediction",
            col(f"{name}_raw").cast("double")
        )

        selected = selected.withColumn(
            f"{name}_prediction",
            col(f"{name}_prediction").cast("double")
        )

    else:
        selected = selected.withColumn(
            f"{name}_prediction",
            col(f"{name}_raw")
        )

    if name in ["lr", "gbt"]:
        selected = selected.withColumn(
            f"{name}_prediction",
            __import__("pyspark").sql.functions.greatest(
                col(f"{name}_prediction"),
                __import__("pyspark").sql.functions.lit(0.0)
            )
        )

    selected = selected.drop(f"{name}_raw")

    if comparison is None:
        comparison = selected
    else:
        comparison = comparison.join(
            selected,
            ["pickup_date", "pickup_hour", "PULocationID", "label"],
            "inner"
        )

matched = comparison.count()

print("Matched records:", matched)

# ------------------------------------------------------------
# 3. OVERALL PERFORMANCE
# ------------------------------------------------------------

print("\n3. OVERALL PERFORMANCE")

model_names = ["lr", "rf", "gbt", "poisson"]

for name in model_names:

    error_col = f"{name}_error"

    comparison = comparison.withColumn(
        error_col,
        col("label") - col(f"{name}_prediction")
    )

overall = comparison.agg(
    count("*").alias("records"),

    *[
        expression
        for name in model_names
        for expression in [
            avg(spark_abs(col(f"{name}_error"))).alias(f"{name}_mae"),
            sqrt(avg(pow(col(f"{name}_error"), 2))).alias(f"{name}_rmse")
        ]
    ]
)

overall.show(truncate=False)

print("\n4. R-SQUARED SCORES")

for name in model_names:

    evaluator = RegressionEvaluator(
        labelCol="label",
        predictionCol=f"{name}_prediction",
        metricName="r2"
    )

    print(name.upper(), "R2:", round(
        evaluator.evaluate(comparison), 6
    ))

# ------------------------------------------------------------
# 5. DAILY PERFORMANCE
# ------------------------------------------------------------

print("\n5. PERFORMANCE BY TESTING DATE")

daily = comparison.groupBy("pickup_date").agg(
    count("*").alias("records"),

    *[
        expression
        for name in model_names
        for expression in [
            avg(spark_abs(col(f"{name}_error")))
            .alias(f"{name}_mae"),

            sqrt(avg(pow(col(f"{name}_error"), 2)))
            .alias(f"{name}_rmse")
        ]
    ]
).orderBy("pickup_date")

daily.show(20, truncate=False)

# ------------------------------------------------------------
# 6. SAVE RESULTS
# ------------------------------------------------------------

OUTPUT = f"{BASE}/final_regression_leaderboard"

overall.write.mode("overwrite").parquet(
    f"{OUTPUT}/overall"
)

daily.write.mode("overwrite").parquet(
    f"{OUTPUT}/daily"
)

comparison.write.mode("overwrite").parquet(
    f"{OUTPUT}/predictions"
)

print("\n6. RESULTS SAVED")
print(OUTPUT)

print("\nFINAL REGRESSION LEADERBOARD COMPLETED.")

spark.stop()
