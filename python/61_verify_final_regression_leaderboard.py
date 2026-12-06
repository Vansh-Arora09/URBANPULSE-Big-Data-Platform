from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, min, max, sum, abs as spark_abs
)
from pyspark.ml.evaluation import RegressionEvaluator

print("\n========== URBANPULSE ==========")
print("PHASE 9: FINAL REGRESSION LEADERBOARD VERIFICATION")
print("==================================================\n")

spark = (
    SparkSession.builder
    .appName("URBANPULSE_FinalRegressionLeaderboardVerification")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

path = (
    "results/machine_learning/"
    "regression/final_regression_leaderboard/predictions"
)

df = spark.read.parquet(path)

models = {
    "Linear Regression": ("lr_prediction", "lr_error"),
    "Random Forest Regression": ("rf_prediction", "rf_error"),
    "GBT Regression": ("gbt_prediction", "gbt_error"),
    "Poisson Regression": ("poisson_prediction", "poisson_error")
}

print("TOTAL RECORDS:", df.count())

for name, (prediction_col, error_col) in models.items():

    print("\n========================================")
    print("MODEL:", name)
    print("========================================")

    stats = df.agg(
        min(col(prediction_col)).alias("minimum"),
        max(col(prediction_col)).alias("maximum"),
        sum(
            (col(prediction_col) < 0).cast("long")
        ).alias("negative_predictions"),
        max(
            spark_abs(
                col(error_col) -
                (col("label") - col(prediction_col))
            )
        ).alias("max_error_difference")
    ).first()

    print("Minimum prediction:", stats["minimum"])
    print("Maximum prediction:", stats["maximum"])
    print("Negative predictions:", stats["negative_predictions"])
    print("Maximum stored error difference:", stats["max_error_difference"])

    for metric in ["rmse", "mae", "r2"]:
        evaluator = RegressionEvaluator(
            labelCol="label",
            predictionCol=prediction_col,
            metricName=metric
        )
        value = evaluator.evaluate(df)
        print(metric.upper() + ":", round(value, 6))

print("\n========== LEADERBOARD VERIFICATION COMPLETED ==========")

spark.stop()