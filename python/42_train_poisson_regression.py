
import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as spark_sum, when
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import GeneralizedLinearRegression
from pyspark.ml.evaluation import RegressionEvaluator


# ============================================================
# URBANPULSE
# PHASE 6: POISSON REGRESSION
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 6: POISSON REGRESSION")
print("================================\n")

spark = (
    SparkSession.builder
    .appName("URBANPULSE_PoissonRegression")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

BASE = "dataset/processed/demand_prediction/model_datasets"
MODEL_PATH = "models/demand_prediction/regression/poisson_regression"
PREDICTION_PATH = "results/machine_learning/regression/poisson_regression"

# ------------------------------------------------------------
# 1. LOAD DATASETS
# ------------------------------------------------------------

print("1. LOADING DATASETS")

train = spark.read.parquet(f"{BASE}/training")
test = spark.read.parquet(f"{BASE}/testing")

print("Training records:", train.count())
print("Testing records:", test.count())

# ------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------------------------------------

print("\n2. PREPARING FEATURES")

zone_indexer = StringIndexer(
    inputCol="PULocationID",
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
        "pickup_day_of_week",
        "is_weekend",
        "previous_hour_demand",
        "previous_day_demand",
        "zone_vector"
    ],
    outputCol="features"
)

# ------------------------------------------------------------
# 3. CONFIGURE POISSON REGRESSION
# ------------------------------------------------------------

print("\n3. CONFIGURING POISSON REGRESSION")

poisson = GeneralizedLinearRegression(
    featuresCol="features",
    labelCol="pickup_count",
    predictionCol="prediction",
    family="poisson",
    link="log",
    maxIter=100,
    regParam=0.01,
    fitIntercept=True
)

pipeline = Pipeline(
    stages=[
        zone_indexer,
        zone_encoder,
        assembler,
        poisson
    ]
)

# ------------------------------------------------------------
# 4. TRAIN MODEL
# ------------------------------------------------------------

print("\n4. TRAINING POISSON MODEL")

start = time.time()

model = pipeline.fit(train)

training_seconds = time.time() - start

print("Training completed.")
print("Training time:", round(training_seconds, 2), "seconds")

# ------------------------------------------------------------
# 5. GENERATE TEST PREDICTIONS
# ------------------------------------------------------------

print("\n5. GENERATING TEST PREDICTIONS")

predictions = model.transform(test)

prediction_output = predictions.select(
    "pickup_date",
    "pickup_hour",
    "PULocationID",
    col("pickup_count").alias("label"),
    col("prediction")
)

prediction_count = prediction_output.count()

print("Prediction records:", prediction_count)
prediction_output.show(10, truncate=False)

# ------------------------------------------------------------
# 6. CHECK PREDICTION VALIDITY
# ------------------------------------------------------------

print("\n6. PREDICTION VALIDATION")

negative_predictions = prediction_output.filter(
    col("prediction") < 0
).count()

null_predictions = prediction_output.filter(
    col("prediction").isNull()
).count()

print("Negative predictions:", negative_predictions)
print("Null predictions:", null_predictions)

# ------------------------------------------------------------
# 7. EVALUATE MODEL
# ------------------------------------------------------------

print("\n7. MODEL EVALUATION")

for metric in ["rmse", "mae", "r2"]:
    evaluator = RegressionEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName=metric
    )

    score = evaluator.evaluate(prediction_output)

    print(f"Poisson {metric.upper()}: {score:.6f}")

# ------------------------------------------------------------
# 8. SAVE MODEL AND PREDICTIONS
# ------------------------------------------------------------

print("\n8. SAVING MODEL AND PREDICTIONS")

model.write().overwrite().save(MODEL_PATH)

prediction_output.write.mode("overwrite").parquet(
    PREDICTION_PATH
)

print("Model saved:", MODEL_PATH)
print("Predictions saved:", PREDICTION_PATH)

print("\nPOISSON REGRESSION COMPLETED.")

spark.stop()
