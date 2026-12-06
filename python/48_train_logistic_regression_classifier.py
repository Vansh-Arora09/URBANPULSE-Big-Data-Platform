
import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, count

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler
)
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


# ============================================================
# URBANPULSE
# PHASE 7: MULTINOMIAL LOGISTIC REGRESSION
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 7: MULTINOMIAL LOGISTIC REGRESSION")
print("==========================================\n")


spark = (
    SparkSession.builder
    .appName("URBANPULSE_MultinomialLogisticRegression")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


BASE = "dataset/processed/demand_prediction/model_datasets"

MODEL_PATH = (
    "models/demand_prediction/classification/"
    "multinomial_logistic_regression"
)

PREDICTION_PATH = (
    "results/machine_learning/classification/"
    "multinomial_logistic_regression"
)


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


print("\n2. TRAINING CLASS DISTRIBUTION")

train.groupBy("demand_level").agg(
    count("*").alias("records")
).orderBy("demand_level").show()


# ------------------------------------------------------------
# 3. SELECT FEATURES
# ------------------------------------------------------------

numeric_features = [
    "pickup_hour",
    "pickup_day_of_week",
    "is_weekend",
    "previous_hour_demand",
    "previous_day_demand"
]

train = train.dropna(
    subset=numeric_features + [
        "PULocationID",
        "label"
    ]
)

test = test.dropna(
    subset=numeric_features + [
        "PULocationID",
        "label"
    ]
)

train = train.withColumn(
    "PULocationID_string",
    col("PULocationID").cast("string")
)

test = test.withColumn(
    "PULocationID_string",
    col("PULocationID").cast("string")
)

print("\n3. FEATURE CONFIGURATION")

print("Numeric features:", numeric_features)
print("Categorical feature: PULocationID")

print("Training records after null removal:", train.count())
print("Testing records after null removal:", test.count())


# ------------------------------------------------------------
# 4. CATEGORICAL FEATURE ENCODING
# ------------------------------------------------------------

zone_indexer = StringIndexer(
    inputCol="PULocationID_string",
    outputCol="zone_index",
    handleInvalid="keep"
)

zone_encoder = OneHotEncoder(
    inputCols=["zone_index"],
    outputCols=["zone_vector"],
    handleInvalid="keep"
)


# ------------------------------------------------------------
# 5. ASSEMBLE FEATURES
# ------------------------------------------------------------

assembler = VectorAssembler(
    inputCols=numeric_features + ["zone_vector"],
    outputCol="raw_features"
)


# ------------------------------------------------------------
# 6. STANDARDIZE FEATURES
# ------------------------------------------------------------

scaler = StandardScaler(
    inputCol="raw_features",
    outputCol="features",
    withMean=False,
    withStd=True
)


# ------------------------------------------------------------
# 7. CONFIGURE MULTINOMIAL LOGISTIC REGRESSION
# ------------------------------------------------------------

lr = LogisticRegression(
    labelCol="label",
    featuresCol="features",
    predictionCol="prediction",
    probabilityCol="probability",
    family="multinomial",
    maxIter=100,
    regParam=0.01,
    elasticNetParam=0.0,
    standardization=False
)


pipeline = Pipeline(
    stages=[
        zone_indexer,
        zone_encoder,
        assembler,
        scaler,
        lr
    ]
)


# ------------------------------------------------------------
# 8. TRAIN MODEL
# ------------------------------------------------------------

print("\n4. MULTINOMIAL LOGISTIC REGRESSION TRAINING STARTED")

start_time = time.time()

model = pipeline.fit(train)

training_time = time.time() - start_time

print("Training completed.")
print("Training time:", round(training_time, 2), "seconds")


# ------------------------------------------------------------
# 9. GENERATE TEST PREDICTIONS
# ------------------------------------------------------------

print("\n5. GENERATING TEST PREDICTIONS")

predictions = model.transform(test).cache()

total_predictions = predictions.count()

print("Total predictions:", total_predictions)


# ------------------------------------------------------------
# 10. OVERALL PERFORMANCE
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


# ------------------------------------------------------------
# 11. CONFUSION MATRIX
# ------------------------------------------------------------

print("\n6. CONFUSION MATRIX")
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

print("\n7. CLASS-WISE PERFORMANCE")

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


# ------------------------------------------------------------
# 13. SAVE MODEL AND PREDICTIONS
# ------------------------------------------------------------

print("\n8. SAVING MODEL AND PREDICTIONS")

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


# ------------------------------------------------------------
# 14. FINAL SUMMARY
# ------------------------------------------------------------

print("\n========== LOGISTIC REGRESSION SUMMARY ==========")

print("Training records:", train.count())
print("Testing records:", total_predictions)

print("Accuracy:", round(accuracy, 6))
print("Weighted F1:", round(weighted_f1, 6))
print("Macro F1:", round(macro_f1, 6))

print("Training time:", round(training_time, 2), "seconds")

print("Model saved:", MODEL_PATH)
print("Predictions saved:", PREDICTION_PATH)

print("==================================================")


predictions.unpersist()

spark.stop()
