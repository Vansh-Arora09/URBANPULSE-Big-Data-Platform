
import os
import time

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.sql.functions import col


# ============================================================
# URBANPULSE
# PHASE 6: GBT REGRESSION MODEL
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 6: GBT REGRESSION MODEL")
print("================================\n")

spark = (
    SparkSession.builder
    .appName("URBANPULSE_GBTRegressor")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

BASE = "dataset/processed/demand_prediction/model_datasets"
MODEL_PATH = "models/demand_prediction/regression/gbt_regressor"
PREDICTION_PATH = "results/machine_learning/regression/gbt_regressor"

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
    outputCol="zone_vector"
)

feature_columns = [
    "pickup_hour",
    "pickup_day_of_week",
    "is_weekend",
    "previous_hour_demand",
    "previous_day_demand",
    "zone_vector"
]

assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features"
)

# ------------------------------------------------------------
# 3. DEFINE GBT MODEL
# ------------------------------------------------------------

print("\n3. CONFIGURING GBTREGRESSOR")

gbt = GBTRegressor(
    featuresCol="features",
    labelCol="pickup_count",
    predictionCol="prediction",
    maxIter=50,
    maxDepth=5,
    stepSize=0.1,
    seed=42
)

pipeline = Pipeline(
    stages=[
        zone_indexer,
        zone_encoder,
        assembler,
        gbt
    ]
)

# ------------------------------------------------------------
# 4. TRAIN
# ------------------------------------------------------------

print("\n4. TRAINING GBT MODEL")

start = time.time()

model = pipeline.fit(train)

training_seconds = time.time() - start

print("Training completed.")
print("Training time:", round(training_seconds, 2), "seconds")

# ------------------------------------------------------------
# 5. PREDICT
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

print("Prediction records:", prediction_output.count())

prediction_output.show(10, truncate=False)

# ------------------------------------------------------------
# 6. EVALUATE
# ------------------------------------------------------------

print("\n6. MODEL EVALUATION")

rmse_evaluator = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="rmse"
)

mae_evaluator = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="mae"
)

r2_evaluator = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="r2"
)

rmse = rmse_evaluator.evaluate(prediction_output)
mae = mae_evaluator.evaluate(prediction_output)
r2 = r2_evaluator.evaluate(prediction_output)

print("GBT RMSE:", round(rmse, 6))
print("GBT MAE :", round(mae, 6))
print("GBT R2   :", round(r2, 6))

# ------------------------------------------------------------
# 7. SAVE MODEL AND PREDICTIONS
# ------------------------------------------------------------

print("\n7. SAVING MODEL AND PREDICTIONS")

model.write().overwrite().save(MODEL_PATH)

prediction_output.write.mode("overwrite").parquet(
    PREDICTION_PATH
)

print("Model saved:", MODEL_PATH)
print("Predictions saved:", PREDICTION_PATH)

print("\nGBT REGRESSION COMPLETED.")

spark.stop()
