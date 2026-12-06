
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, sum as spark_sum
from pyspark.ml.evaluation import (
    RegressionEvaluator,
    MulticlassClassificationEvaluator
)

# ============================================================
# URBANPULSE
# PHASE 9: INDEPENDENT SAVED MODEL METRIC VERIFICATION
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 9: INDEPENDENT METRIC VERIFICATION")
print("==========================================\n")

spark = (
    SparkSession.builder
    .appName("URBANPULSE_IndependentMetricVerification")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

BASE = "results/machine_learning"

CLASSIFICATION = {
    "Multinomial Logistic Regression":
        f"{BASE}/classification/multinomial_logistic_regression",

    "Random Forest Classification":
        f"{BASE}/classification/random_forest",

    "Random Forest VectorIndexer":
        f"{BASE}/classification/random_forest_vector_indexer"
}

REGRESSION = {
    "GBT Regression":
        f"{BASE}/regression/gbt_regressor",

    "Linear Regression":
        f"{BASE}/regression/linear_regression",

    "Linear Regression Clipped":
        f"{BASE}/regression/linear_regression_clipped",

    "Poisson Regression":
        f"{BASE}/regression/poisson_regression",

    "Random Forest Regression":
        f"{BASE}/regression/random_forest_regressor"
}

# ------------------------------------------------------------
# 1. CLASSIFICATION METRICS
# ------------------------------------------------------------

print("\n========== CLASSIFICATION METRICS ==========")

for name, path in CLASSIFICATION.items():

    print("\nMODEL:", name)

    df = spark.read.parquet(path)

    accuracy = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy"
    ).evaluate(df)

    weighted_f1 = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="f1"
    ).evaluate(df)

    matrix_rows = (
        df.groupBy("label", "prediction")
        .agg(count("*").alias("records"))
        .collect()
    )

    matrix = {
        (int(row["label"]), int(row["prediction"])):
        row["records"]
        for row in matrix_rows
    }

    f1_values = []

    for class_id in range(4):

        tp = matrix.get((class_id, class_id), 0)

        actual_total = sum(
            matrix.get((class_id, p), 0)
            for p in range(4)
        )

        predicted_total = sum(
            matrix.get((a, class_id), 0)
            for a in range(4)
        )

        precision = (
            tp / predicted_total
            if predicted_total else 0.0
        )

        recall = (
            tp / actual_total
            if actual_total else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        f1_values.append(f1)

    macro_f1 = sum(f1_values) / 4

    print("Records:", df.count())
    print("Accuracy:", round(accuracy, 6))
    print("Weighted F1:", round(weighted_f1, 6))
    print("Macro F1:", round(macro_f1, 6))

# ------------------------------------------------------------
# 2. REGRESSION METRICS
# ------------------------------------------------------------

print("\n========== REGRESSION METRICS ==========")

for name, path in REGRESSION.items():

    print("\nMODEL:", name)

    df = spark.read.parquet(path)

    results = {}

    for metric in ["rmse", "mae", "r2"]:

        evaluator = RegressionEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName=metric
        )

        results[metric] = evaluator.evaluate(df)

    print("Records:", df.count())
    print("RMSE:", round(results["rmse"], 6))
    print("MAE:", round(results["mae"], 6))
    print("R2:", round(results["r2"], 6))

print("\n========== VERIFICATION COMPLETED ==========")

spark.stop()
