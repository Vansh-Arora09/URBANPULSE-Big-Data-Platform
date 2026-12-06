from pyspark.ml.feature import OneHotEncoder
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, count
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


# ============================================================
# URBANPULSE
# PHASE 7: RANDOM FOREST CLASSIFICATION
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 7: RANDOM FOREST CLASSIFICATION")
print("=======================================\n")


spark = (
    SparkSession.builder
    .appName("URBANPULSE_RandomForestClassifier")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


BASE = "dataset/processed/demand_prediction/model_datasets"

MODEL_PATH = "models/demand_prediction/classification/random_forest"
PREDICTION_PATH = "results/machine_learning/classification/random_forest"


# ------------------------------------------------------------
# 1. LOAD DATASETS
# ------------------------------------------------------------

train = spark.read.parquet(f"{BASE}/training")
test = spark.read.parquet(f"{BASE}/testing")

print("1. DATASETS LOADED")
print("Training records:", train.count())
print("Testing records:", test.count())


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

print("\n2. LABEL DISTRIBUTION")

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

train = train.dropna(subset=feature_columns + ["label"])
test = test.dropna(subset=feature_columns + ["label"])

# Convert zone ID to string so it is indexed categorically.
train = train.withColumn(
    "PULocationID_string",
    col("PULocationID").cast("string")
)

test = test.withColumn(
    "PULocationID_string",
    col("PULocationID").cast("string")
)

print("\n3. FEATURE CONFIGURATION")
print("Features:", feature_columns)
print("Training records after null removal:", train.count())
print("Testing records after null removal:", test.count())


# ------------------------------------------------------------
# 4. BUILD RANDOM FOREST PIPELINE
# ------------------------------------------------------------

zone_indexer = StringIndexer(
    inputCol="PULocationID_string",
    outputCol="zone_index",
    handleInvalid="keep"
)

zone_encoder = OneHotEncoder(
    inputCol="zone_index",
    outputCol="zone_vector",
    handleInvalid="keep"
)
assembler = VectorAssembler(
    inputCols=[
    "pickup_hour",
    "zone_vector",
    "pickup_day_of_week",
    "is_weekend",
    "previous_hour_demand",
    "previous_day_demand"
    ],
    outputCol="features"
)

rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    predictionCol="prediction",
    probabilityCol="probability",
    numTrees=80,
    maxDepth=10,
    maxBins=300,
    seed=42
)

pipeline = Pipeline(
    stages=[
        zone_indexer,
	zone_encoder,
        assembler,
        rf
    ]
)


# ------------------------------------------------------------
# 5. TRAIN MODEL
# ------------------------------------------------------------

print("\n4. RANDOM FOREST TRAINING STARTED")

import time

start_time = time.time()

model = pipeline.fit(train)

training_time = time.time() - start_time

print("Training completed.")
print("Training time:", round(training_time, 2), "seconds")


# ------------------------------------------------------------
# 6. GENERATE TEST PREDICTIONS
# ------------------------------------------------------------

print("\n5. GENERATING TEST PREDICTIONS")

predictions = model.transform(test).cache()

total_predictions = predictions.count()

print("Total predictions:", total_predictions)


# ------------------------------------------------------------
# 7. OVERALL CLASSIFICATION METRICS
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

print("\n6. OVERALL PERFORMANCE")
print("--------------------------------")
print("Accuracy:", round(accuracy, 6))
print("Weighted F1:", round(weighted_f1, 6))
print("Training time:", round(training_time, 2), "seconds")


# ------------------------------------------------------------
# 8. CONFUSION MATRIX
# ------------------------------------------------------------

print("\n7. CONFUSION MATRIX")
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
# 9. CLASS-WISE PRECISION, RECALL AND F1
# ------------------------------------------------------------

print("\n8. CLASS-WISE PERFORMANCE")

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
# 10. SAVE MODEL AND PREDICTIONS
# ------------------------------------------------------------

print("\n9. SAVING MODEL AND PREDICTIONS")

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
# 11. FINAL SUMMARY
# ------------------------------------------------------------

print("\n========== RANDOM FOREST SUMMARY ==========")
print("Training records:", train.count())
print("Testing records:", total_predictions)
print("Accuracy:", round(accuracy, 6))
print("Weighted F1:", round(weighted_f1, 6))
print("Macro F1:", round(macro_f1, 6))
print("Training time:", round(training_time, 2), "seconds")
print("============================================")

predictions.unpersist()
spark.stop()
