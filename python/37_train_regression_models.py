
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler
)

from pyspark.ml.regression import (
    LinearRegression,
    RandomForestRegressor
)

from pyspark.ml.evaluation import RegressionEvaluator


# ============================================================
# URBANPULSE
# PHASE 6: REGRESSION MODEL TRAINING
# ============================================================

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Regression_Model_Training")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

TRAIN_PATH = (
    "dataset/processed/demand_prediction/model_datasets/training"
)

TEST_PATH = (
    "dataset/processed/demand_prediction/model_datasets/testing"
)

MODEL_BASE = "models/demand_prediction/regression"
RESULT_BASE = "results/machine_learning/regression"

print("\n========== URBANPULSE ==========")
print("PHASE 6: REGRESSION MODEL TRAINING")
print("=================================\n")


# ------------------------------------------------------------
# 1. LOAD PREPARED DATASETS
# ------------------------------------------------------------

training = spark.read.parquet(TRAIN_PATH)
testing = spark.read.parquet(TEST_PATH)

training = training.withColumn(
    "zone_id",
    col("PULocationID").cast("string")
)

testing = testing.withColumn(
    "zone_id",
    col("PULocationID").cast("string")
)

training = training.withColumn(
    "label",
    col("pickup_count").cast("double")
)

testing = testing.withColumn(
    "label",
    col("pickup_count").cast("double")
)

print("1. DATASETS LOADED")
print("Training records:", training.count())
print("Testing records:", testing.count())


# ------------------------------------------------------------
# 2. FEATURE ENGINEERING PIPELINE
# ------------------------------------------------------------

zone_indexer = StringIndexer(
    inputCol="zone_id",
    outputCol="zone_index",
    handleInvalid="keep"
)

zone_encoder = OneHotEncoder(
    inputCols=["zone_index"],
    outputCols=["zone_vector"],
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
    outputCol="features",
    handleInvalid="error"
)

print("\n2. FEATURE PIPELINE CONFIGURED")
print("Categorical feature: PULocationID")
print("Encoding: StringIndexer + OneHotEncoder")
print("Numerical features: 5")
print("Combined feature vector: features")


# ------------------------------------------------------------
# 3. EVALUATION CONFIGURATION
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 4. MODEL TRAINING FUNCTION
# ------------------------------------------------------------

def train_and_evaluate(model_name, estimator):

    print("\n" + "=" * 55)
    print("TRAINING:", model_name)
    print("=" * 55)

    pipeline = Pipeline(
        stages=[
            zone_indexer,
            zone_encoder,
            assembler,
            estimator
        ]
    )

    model = pipeline.fit(training)

    print("Model training completed.")

    predictions = model.transform(testing)

    rmse = rmse_evaluator.evaluate(predictions)
    mae = mae_evaluator.evaluate(predictions)
    r2 = r2_evaluator.evaluate(predictions)

    print("\nTESTING PERFORMANCE")
    print("RMSE:", rmse)
    print("MAE :", mae)
    print("R2  :", r2)

    print("\nSAMPLE PREDICTIONS")

    predictions.select(
        "pickup_date",
        "pickup_hour",
        "PULocationID",
        "label",
        "prediction"
    ).show(10, truncate=False)

    model_path = MODEL_BASE + "/" + model_name
    prediction_path = RESULT_BASE + "/" + model_name

    model.write().overwrite().save(model_path)

    predictions.select(
        "pickup_date",
        "pickup_hour",
        "PULocationID",
        "label",
        "prediction"
    ).write.mode("overwrite").parquet(prediction_path)

    print("\nMODEL SAVED:", model_path)
    print("PREDICTIONS SAVED:", prediction_path)

    return {
        "model": model_name,
        "rmse": rmse,
        "mae": mae,
        "r2": r2
    }


# ------------------------------------------------------------
# 5. LINEAR REGRESSION
# ------------------------------------------------------------

linear_regression = LinearRegression(
    featuresCol="features",
    labelCol="label",
    predictionCol="prediction",
    maxIter=50,
    regParam=0.01,
    elasticNetParam=0.1
)

linear_results = train_and_evaluate(
    "linear_regression",
    linear_regression
)


# ------------------------------------------------------------
# 6. RANDOM FOREST REGRESSION
# ------------------------------------------------------------

random_forest = RandomForestRegressor(
    featuresCol="features",
    labelCol="label",
    predictionCol="prediction",
    numTrees=50,
    maxDepth=12,
    seed=42
)

forest_results = train_and_evaluate(
    "random_forest_regressor",
    random_forest
)


# ------------------------------------------------------------
# 7. MODEL COMPARISON
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("REGRESSION MODEL COMPARISON")
print("=" * 60)

print(
    "{:<28} {:>12} {:>12} {:>12}".format(
        "MODEL", "RMSE", "MAE", "R2"
    )
)

for result in [linear_results, forest_results]:

    print(
        "{:<28} {:>12.4f} {:>12.4f} {:>12.4f}".format(
            result["model"],
            result["rmse"],
            result["mae"],
            result["r2"]
        )
    )

print("\nREGRESSION MODEL TRAINING COMPLETED.")

spark.stop()
