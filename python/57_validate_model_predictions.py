
import os
import math
from pyspark.sql.functions import col, isnan
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import col, isnan, sum as spark_sum, when

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_PATH = os.path.join(
    BASE_DIR,
    "dataset/processed/demand_prediction/model_datasets/testing"
)

FEATURES = [
    "pickup_hour",
    "PULocationID",
    "pickup_day_of_week",
    "is_weekend",
    "previous_hour_demand",
    "previous_day_demand"
]

MODELS = {
    "Multinomial Logistic Regression": (
        "models/demand_prediction/classification/multinomial_logistic_regression",
        "classification"
    ),
    "Random Forest Classification": (
        "models/demand_prediction/classification/random_forest",
        "classification"
    ),
    "Random Forest VectorIndexer": (
        "models/demand_prediction/classification/random_forest_vector_indexer",
        "classification"
    ),
    "GBT Regression": (
        "models/demand_prediction/regression/gbt_regressor",
        "regression"
    ),
    "Linear Regression": (
        "models/demand_prediction/regression/linear_regression",
        "regression"
    ),
    "Poisson Regression": (
        "models/demand_prediction/regression/poisson_regression",
        "regression"
    ),
    "Random Forest Regression": (
        "models/demand_prediction/regression/random_forest_regressor",
        "regression"
    )
}

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Model_Prediction_Validation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\n========== URBANPULSE ==========")
print("SAVED MODEL PREDICTION VALIDATION")
print("================================")

test_df = spark.read.parquet(TEST_PATH)

expected_count = test_df.count()
input_df = (
    test_df
    .withColumn(
        "zone_id",
        col("PULocationID").cast("string")
    )
    .withColumn(
        "PULocationID_string",
        col("PULocationID").cast("string")
    )
)

print(f"\nTEST RECORDS: {expected_count}")
print(f"FEATURE COUNT: {len(FEATURES)}")
print(f"FEATURES: {FEATURES}")

passed = 0
failed = 0

for name, (relative_path, model_type) in MODELS.items():

    model_path = os.path.join(BASE_DIR, relative_path)

    print(f"\n{'=' * 12} {name} {'=' * 12}")

    try:
        model = PipelineModel.load(model_path)
        predictions = model.transform(input_df)

        prediction_count = predictions.count()

        invalid_condition = (
            col("prediction").isNull()
        )

        if model_type == "regression":
            invalid_condition = (
                invalid_condition |
                isnan(col("prediction"))
            )

        invalid_count = (
            predictions
            .filter(invalid_condition)
            .count()
        )

        if prediction_count > 0:
            stats = predictions.agg(
                {"prediction": "min"}
            ).first()

            min_prediction = stats[0]

            max_prediction = (
                predictions
                .agg({"prediction": "max"})
                .first()[0]
            )
        else:
            min_prediction = None
            max_prediction = None

        print(f"Expected records: {expected_count}")
        print(f"Predicted records: {prediction_count}")
        print(f"Invalid predictions: {invalid_count}")
        print(f"Minimum prediction: {min_prediction}")
        print(f"Maximum prediction: {max_prediction}")

        print("\nSAMPLE PREDICTIONS:")
        predictions.select(
            "prediction"
        ).show(5, truncate=False)

        if (
            prediction_count == expected_count
            and invalid_count == 0
        ):
            print("STATUS: PASS")
            passed += 1
        else:
            print("STATUS: FAIL")
            failed += 1

    except Exception as error:
        print("STATUS: FAIL")
        print(f"ERROR: {str(error)}")
        failed += 1

print("\n========== FINAL SUMMARY ==========")
print(f"Total models: {len(MODELS)}")
print(f"Successful prediction tests: {passed}")
print(f"Failed prediction tests: {failed}")

if failed == 0:
    print("RESULT: ALL SEVEN MODELS GENERATED VALID PREDICTIONS")
else:
    print("RESULT: INVESTIGATION REQUIRED")

print("===================================")

spark.stop()
