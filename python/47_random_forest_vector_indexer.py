
import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, count

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, VectorIndexer
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


# ============================================================
# URBANPULSE
# PHASE 7: RANDOM FOREST WITH VECTOR INDEXER
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 7: RANDOM FOREST CLASSIFICATION")
print("VECTOR INDEXER EXPERIMENT")
print("=======================================\n")


spark = (
    SparkSession.builder
    .appName("URBANPULSE_RandomForest_VectorIndexer")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


BASE = "dataset/processed/demand_prediction/model_datasets"

MODEL_PATH = (
    "models/demand_prediction/classification/"
    "random_forest_vector_indexer"
)

PREDICTION_PATH = (
    "results/machine_learning/classification/"
    "random_forest_vector_indexer"
)


# ------------------------------------------------------------
# 1. LOAD DATASETS
# ------------------------------------------------------------

train = spark.read.parquet(f"{BASE}/training")
test = spark.read.parquet(f"{BASE}/testing")

print("1. DATASETS LOADED")

training_records = train.count()
testing_records = test.count()

print("Training records:", training_records)
print("Testing records:", testing_records)


# ------------------------------------------------------------
# 2. ENCODE TARGET LABELS
# ------------------------------------------------------------

def add_numeric_label(df):

    return df.withColumn(
        "label",
        when(col("demand_level") == "Low", 0.0)
        .when(col("demand_level") == "Medium", 1.0)
        .when(col("demand_level") == "High", 2.0)
        .when(col("demand_level") == "Very High", 3.0)
        .otherwise(None)
    )


train = add_numeric_label(train)
test = add_numeric_label(test)


print("\n2. TRAINING LABEL DISTRIBUTION")

train.groupBy("demand_level").agg(
    count("*").alias("records")
).orderBy("demand_level").show()


# ------------------------------------------------------------
# 3. SELECT INPUT FEATURES
# ------------------------------------------------------------

feature_columns = [
    "pickup_hour",
    "PULocationID",
    "pickup_day_of_week",
    "is_weekend",
    "previous_hour_demand",
    "previous_day_demand"
]

train = train.dropna(
    subset=feature_columns + ["label"]
)

test = test.dropna(
    subset=feature_columns + ["label"]
)


print("\n3. FEATURE CONFIGURATION")

print("Features:", feature_columns)
print("Training records after null removal:", train.count())
print("Testing records after null removal:", test.count())


# ------------------------------------------------------------
# 4. BUILD FEATURE ASSEMBLER
# ------------------------------------------------------------

assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features"
)


# ------------------------------------------------------------
# 5. APPLY VECTOR INDEXER
# ------------------------------------------------------------

vector_indexer = VectorIndexer(
    inputCol="features",
    outputCol="indexedFeatures",
    maxCategories=300,
    handleInvalid="keep"
)


# ------------------------------------------------------------
# 6. CONFIGURE RANDOM FOREST
# ------------------------------------------------------------

rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="indexedFeatures",
    predictionCol="prediction",
    probabilityCol="probability",
    numTrees=80,
    maxDepth=10,
    maxBins=300,
    seed=42
)


pipeline = Pipeline(
    stages=[
        assembler,
        vector_indexer,
        rf
    ]
)


# ------------------------------------------------------------
# 7. TRAIN MODEL
# ------------------------------------------------------------

print("\n4. RANDOM FOREST TRAINING STARTED")

start_time = time.time()

model = pipeline.fit(train)

training_time = time.time() - start_time

print("\nTraining completed.")
print("Training time:", round(training_time, 2), "seconds")


# ------------------------------------------------------------
# 8. INSPECT CATEGORICAL FEATURE DETECTION
# ------------------------------------------------------------

print("\n5. VECTOR INDEXER FEATURE INSPECTION")

fitted_vector_indexer = model.stages[1]

category_map = fitted_vector_indexer.categoryMaps

feature_names = feature_columns

if category_map:

    print("Categorical features detected:")

    for feature_index in sorted(category_map.keys()):

        feature_name = feature_names[feature_index]

        category_count = len(category_map[feature_index])

        print(
            f"Feature index {feature_index}: "
            f"{feature_name} "
            f"({category_count} categories)"
        )

else:

    print("No categorical features detected.")


print("\nTotal categorical features detected:", len(category_map))


# ------------------------------------------------------------
# 9. GENERATE TEST PREDICTIONS
# ------------------------------------------------------------

print("\n6. GENERATING TEST PREDICTIONS")

predictions = model.transform(test).cache()

total_predictions = predictions.count()

print("Total predictions:", total_predictions)


# ------------------------------------------------------------
# 10. OVERALL CLASSIFICATION METRICS
# ------------------------------------------------------------

accuracy_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

weighted_f1_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

accuracy = accuracy_evaluator.evaluate(predictions)

weighted_f1 = weighted_f1_evaluator.evaluate(predictions)


print("\n7. OVERALL PERFORMANCE")
print("--------------------------------")
print("Accuracy:", round(accuracy, 6))
print("Weighted F1:", round(weighted_f1, 6))
print("Training time:", round(training_time, 2), "seconds")


# ------------------------------------------------------------
# 11. CONFUSION MATRIX
# ------------------------------------------------------------

print("\n8. CONFUSION MATRIX")
print("Rows = Actual class")
print("Columns = Predicted class")

predictions.groupBy(
    "label",
    "prediction"
).agg(
    count("*").alias("records")
).orderBy(
    "label",
    "prediction"
).show(30)


# ------------------------------------------------------------
# 12. CLASS-WISE PRECISION, RECALL AND F1
# ------------------------------------------------------------

print("\n9. CLASS-WISE PERFORMANCE")

class_names = {
    0: "Low",
    1: "Medium",
    2: "High",
    3: "Very High"
}

class_counts = predictions.groupBy(
    "label",
    "prediction"
).agg(
    count("*").alias("records")
).collect()


matrix = {}

for row in class_counts:

    actual = int(row["label"])
    predicted = int(row["prediction"])

    matrix[(actual, predicted)] = row["records"]


macro_f1_values = []

print(
    f"{'CLASS':<12}"
    f"{'PRECISION':>12}"
    f"{'RECALL':>12}"
    f"{'F1-SCORE':>12}"
)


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
        if predicted_total > 0 else 0.0
    )

    recall = (
        tp / actual_total
        if actual_total > 0 else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    macro_f1_values.append(f1)

    print(
        f"{class_names[class_id]:<12}"
        f"{precision:>12.4f}"
        f"{recall:>12.4f}"
        f"{f1:>12.4f}"
    )


macro_f1 = sum(macro_f1_values) / len(macro_f1_values)


print("\nMacro F1:", round(macro_f1, 6))


# ------------------------------------------------------------
# 13. SAVE MODEL AND PREDICTIONS
# ------------------------------------------------------------

print("\n10. SAVING MODEL AND PREDICTIONS")

model.write().overwrite().save(MODEL_PATH)

predictions.select(
    "pickup_date",
    "pickup_hour",
    "PULocationID",
    "demand_level",
    "label",
    "prediction",
    "probability"
).write.mode("overwrite").parquet(PREDICTION_PATH)


print("Model saved:", MODEL_PATH)
print("Predictions saved:", PREDICTION_PATH)


# ------------------------------------------------------------
# 14. FINAL SUMMARY
# ------------------------------------------------------------

print("\n========== RANDOM FOREST SUMMARY ==========")

print("Training records:", train.count())
print("Testing records:", total_predictions)

print("Accuracy:", round(accuracy, 6))
print("Weighted F1:", round(weighted_f1, 6))
print("Macro F1:", round(macro_f1, 6))

print("Categorical features:", len(category_map))
print("Training time:", round(training_time, 2), "seconds")

print("============================================")


predictions.unpersist()

spark.stop()
