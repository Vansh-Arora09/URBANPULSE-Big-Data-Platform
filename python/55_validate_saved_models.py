
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATHS = {
    "Multinomial Logistic Regression":
        "models/demand_prediction/classification/multinomial_logistic_regression",

    "Random Forest Classification":
        "models/demand_prediction/classification/random_forest",

    "Random Forest VectorIndexer":
        "models/demand_prediction/classification/random_forest_vector_indexer",

    "GBT Regression":
        "models/demand_prediction/regression/gbt_regressor",

    "Linear Regression":
        "models/demand_prediction/regression/linear_regression",

    "Poisson Regression":
        "models/demand_prediction/regression/poisson_regression",

    "Random Forest Regression":
        "models/demand_prediction/regression/random_forest_regressor"
}

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Saved_Model_Validation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\n========== URBANPULSE ==========")
print("SAVED ML MODEL LOAD VALIDATION")
print("================================\n")

passed = 0
failed = 0

for name, relative_path in MODEL_PATHS.items():

    model_path = os.path.join(BASE_DIR, relative_path)

    print(f"\nMODEL: {name}")
    print(f"PATH: {model_path}")

    try:
        if not os.path.isdir(model_path):
            raise FileNotFoundError("Model directory does not exist")

        model = PipelineModel.load(model_path)

        print("STATUS: PASS")
        print(f"PIPELINE STAGES: {len(model.stages)}")

        for index, stage in enumerate(model.stages):
            print(f"  Stage {index + 1}: {stage.__class__.__name__}")

        passed += 1

    except Exception as error:
        print("STATUS: FAIL")
        print(f"ERROR: {str(error)}")
        failed += 1

print("\n========== VALIDATION SUMMARY ==========")
print(f"Total models: {len(MODEL_PATHS)}")
print(f"Successfully loaded: {passed}")
print(f"Failed: {failed}")

if failed == 0:
    print("\nRESULT: ALL SAVED MODELS LOADED SUCCESSFULLY")
else:
    print("\nRESULT: SOME MODELS REQUIRE INVESTIGATION")

print("\n========================================")

spark.stop()
