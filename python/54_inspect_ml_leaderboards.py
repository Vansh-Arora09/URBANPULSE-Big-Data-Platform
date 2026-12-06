
from pyspark.sql import SparkSession

BASE = "results/machine_learning"

DATASETS = {
    "REGRESSION LEADERBOARD":
        f"{BASE}/regression/final_regression_leaderboard/overall",

    "CLASSIFICATION LEADERBOARD":
        f"{BASE}/classification/final_classification_leaderboard/overall"
}

spark = (
    SparkSession.builder
    .appName("UrbanPulse_ML_Leaderboard_Inspection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\n========== URBANPULSE ==========")
print("PHASE 8: ML LEADERBOARD INSPECTION")
print("=================================\n")

for name, path in DATASETS.items():

    print(f"\n{'=' * 55}")
    print(name)
    print(f"{'=' * 55}")

    df = spark.read.parquet(path)

    print("\nSCHEMA")
    df.printSchema()

    print("\nTOTAL RECORDS:", df.count())

    print("\nCOLUMNS:")
    print(df.columns)

    print("\nDATA:")
    df.show(30, truncate=False)

spark.stop()
