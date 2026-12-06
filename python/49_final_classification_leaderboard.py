
import os
from collections import defaultdict

from pyspark.sql import SparkSession
from pyspark.sql.functions import col


# ============================================================
# URBANPULSE
# PHASE 7: FINAL CLASSIFICATION LEADERBOARD
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 7: FINAL CLASSIFICATION LEADERBOARD")
print("==========================================\n")


# ------------------------------------------------------------
# 1. SPARK SESSION
# ------------------------------------------------------------

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Final_Classification_Leaderboard")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ------------------------------------------------------------
# 2. PATHS AND MODEL CONFIGURATION
# ------------------------------------------------------------

BASE_PATH = "results/machine_learning/classification"

MODEL_PATHS = {
    "Random Forest - One Hot": (
        f"{BASE_PATH}/random_forest"
    ),
    "Random Forest - VectorIndexer": (
        f"{BASE_PATH}/random_forest_vector_indexer"
    ),
    "Multinomial Logistic Regression": (
        f"{BASE_PATH}/multinomial_logistic_regression"
    )
}

OUTPUT_PATH = f"{BASE_PATH}/final_classification_leaderboard"

CLASS_NAMES = {
    0: "Low",
    1: "Medium",
    2: "High",
    3: "Very High"
}

EXPECTED_CLASSES = [0, 1, 2, 3]


# ------------------------------------------------------------
# 3. LOAD PREDICTIONS
# ------------------------------------------------------------

predictions = {}

print("1. LOADING MODEL PREDICTIONS\n")

for model_name, path in MODEL_PATHS.items():

    df = spark.read.parquet(path)

    required_columns = {
        "label",
        "prediction",
        "pickup_date"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{model_name} is missing columns: {missing}"
        )

    predictions[model_name] = df.select(
        "pickup_date",
        col("label").cast("int").alias("label"),
        col("prediction").cast("int").alias("prediction")
    )

    count = predictions[model_name].count()

    print(f"{model_name}: {count:,} predictions")


# ------------------------------------------------------------
# 4. VERIFY TEST SET CONSISTENCY
# ------------------------------------------------------------

print("\n2. VERIFYING TEST SET CONSISTENCY\n")

record_counts = {
    name: df.count()
    for name, df in predictions.items()
}

if len(set(record_counts.values())) != 1:
    raise ValueError(
        "Prediction counts differ between models."
    )

expected_count = next(iter(record_counts.values()))

print(f"Common prediction count: {expected_count:,}")

for model_name, df in predictions.items():

    invalid = df.filter(
        (~col("label").isin(EXPECTED_CLASSES)) |
        (~col("prediction").isin(EXPECTED_CLASSES))
    ).count()

    if invalid:
        raise ValueError(
            f"{model_name} contains {invalid} invalid class values."
        )

    print(f"{model_name}: class labels validated")


# ------------------------------------------------------------
# 5. BUILD CONFUSION COUNTS
# ------------------------------------------------------------

print("\n3. CALCULATING CLASSIFICATION METRICS\n")

overall_rows = []
class_rows = []
daily_rows = []

for model_name, df in predictions.items():

    grouped = (
        df.groupBy("label", "prediction")
        .count()
        .collect()
    )

    confusion = defaultdict(int)

    for row in grouped:
        confusion[(int(row["label"]), int(row["prediction"]))] = (
            int(row["count"])
        )

    total = sum(confusion.values())
    correct = sum(
        confusion[(label, label)]
        for label in EXPECTED_CLASSES
    )

    accuracy = correct / total if total else 0.0

    model_class_metrics = []

    for label in EXPECTED_CLASSES:

        tp = confusion[(label, label)]

        support = sum(
            confusion[(label, pred)]
            for pred in EXPECTED_CLASSES
        )

        predicted_count = sum(
            confusion[(actual, label)]
            for actual in EXPECTED_CLASSES
        )

        precision = (
            tp / predicted_count
            if predicted_count else 0.0
        )

        recall = (
            tp / support
            if support else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        model_class_metrics.append({
            "label": label,
            "class_name": CLASS_NAMES[label],
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        class_rows.append((
            model_name,
            label,
            CLASS_NAMES[label],
            support,
            precision,
            recall,
            f1
        ))

    macro_f1 = sum(
        item["f1_score"]
        for item in model_class_metrics
    ) / len(EXPECTED_CLASSES)

    weighted_f1 = sum(
        item["f1_score"] * item["support"]
        for item in model_class_metrics
    ) / total if total else 0.0

    overall_rows.append((
        model_name,
        total,
        accuracy,
        weighted_f1,
        macro_f1
    ))

    print(f"\n{model_name}")
    print(f"  Accuracy:   {accuracy * 100:.4f}%")
    print(f"  Weighted F1:{weighted_f1 * 100:.4f}%")
    print(f"  Macro F1:   {macro_f1 * 100:.4f}%")


# ------------------------------------------------------------
# 6. DAILY PERFORMANCE COMPARISON
# ------------------------------------------------------------

print("\n4. CALCULATING DAILY PERFORMANCE\n")

for model_name, df in predictions.items():

    daily_counts = (
        df.groupBy("pickup_date", "label", "prediction")
        .count()
        .collect()
    )

    daily_confusions = defaultdict(lambda: defaultdict(int))

    for row in daily_counts:

        date = str(row["pickup_date"])

        key = (
            int(row["label"]),
            int(row["prediction"])
        )

        daily_confusions[date][key] += int(row["count"])

    for date, confusion in sorted(daily_confusions.items()):

        total = sum(confusion.values())

        correct = sum(
            confusion[(label, label)]
            for label in EXPECTED_CLASSES
        )

        accuracy = correct / total if total else 0.0

        daily_f1_values = []
        daily_weighted_f1_sum = 0.0

        for label in EXPECTED_CLASSES:

            tp = confusion[(label, label)]

            support = sum(
                confusion[(label, pred)]
                for pred in EXPECTED_CLASSES
            )

            predicted_count = sum(
                confusion[(actual, label)]
                for actual in EXPECTED_CLASSES
            )

            precision = (
                tp / predicted_count
                if predicted_count else 0.0
            )

            recall = (
                tp / support
                if support else 0.0
            )

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            )

            daily_f1_values.append(f1)
            daily_weighted_f1_sum += f1 * support

        macro_f1 = sum(daily_f1_values) / len(EXPECTED_CLASSES)

        weighted_f1 = (
            daily_weighted_f1_sum / total
            if total else 0.0
        )

        daily_rows.append((
            model_name,
            date,
            total,
            accuracy,
            weighted_f1,
            macro_f1
        ))


# ------------------------------------------------------------
# 7. CREATE OUTPUT DATAFRAMES
# ------------------------------------------------------------

overall_df = spark.createDataFrame(
    overall_rows,
    [
        "model",
        "total_predictions",
        "accuracy",
        "weighted_f1",
        "macro_f1"
    ]
).orderBy(col("macro_f1").desc())

class_df = spark.createDataFrame(
    class_rows,
    [
        "model",
        "class_label",
        "class_name",
        "support",
        "precision",
        "recall",
        "f1_score"
    ]
).orderBy("model", "class_label")

daily_df = spark.createDataFrame(
    daily_rows,
    [
        "model",
        "pickup_date",
        "total_predictions",
        "accuracy",
        "weighted_f1",
        "macro_f1"
    ]
).orderBy("pickup_date", "model")


# ------------------------------------------------------------
# 8. DISPLAY FINAL LEADERBOARD
# ------------------------------------------------------------

print("\n5. FINAL CLASSIFICATION LEADERBOARD")
print("====================================\n")

overall_df.show(truncate=False)


print("\n6. CLASS-WISE PERFORMANCE")
print("=========================\n")

class_df.show(30, truncate=False)


print("\n7. DAILY MODEL PERFORMANCE")
print("===========================\n")

daily_df.show(30, truncate=False)


# ------------------------------------------------------------
# 9. SAVE RESULTS
# ------------------------------------------------------------

print("\n8. SAVING FINAL CLASSIFICATION RESULTS\n")

overall_df.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/overall"
)

class_df.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/class_metrics"
)

daily_df.write.mode("overwrite").parquet(
    f"{OUTPUT_PATH}/daily"
)

print("Overall leaderboard saved.")
print("Class-wise metrics saved.")
print("Daily performance saved.")


# ------------------------------------------------------------
# 10. FINAL SUMMARY
# ------------------------------------------------------------

winner = overall_df.first()

print("\n========== FINAL SUMMARY ==========")
print(f"Best model by Macro F1: {winner['model']}")
print(f"Macro F1: {winner['macro_f1'] * 100:.4f}%")
print(f"Accuracy: {winner['accuracy'] * 100:.4f}%")
print("===================================\n")

print("PHASE 7 CLASSIFICATION LEADERBOARD COMPLETED.")

spark.stop()
