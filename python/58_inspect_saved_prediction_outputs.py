
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, isnan, when, count

# ============================================================
# URBANPULSE
# PHASE 9: SAVED PREDICTION OUTPUT INTEGRITY AUDIT
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 9: SAVED PREDICTION OUTPUT INTEGRITY AUDIT")
print("================================================\n")

spark = (
    SparkSession.builder
    .appName("URBANPULSE_SavedPredictionOutputAudit")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

BASE = "results/machine_learning"

DATASETS = {
    "Multinomial Logistic Regression":
        f"{BASE}/classification/multinomial_logistic_regression",

    "Random Forest Classification":
        f"{BASE}/classification/random_forest",

    "Random Forest VectorIndexer":
        f"{BASE}/classification/random_forest_vector_indexer",

    "GBT Regression":
        f"{BASE}/regression/gbt_regressor",

    "Linear Regression":
        f"{BASE}/regression/linear_regression",

    "Linear Regression Clipped":
        f"{BASE}/regression/linear_regression_clipped",

    "Poisson Regression":
        f"{BASE}/regression/poisson_regression",

    "Random Forest Regression":
        f"{BASE}/regression/random_forest_regressor"
}

EXPECTED_RECORDS = 37584

passed = 0
failed = 0

for name, path in DATASETS.items():

    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)

    try:
        df = spark.read.parquet(path)

        total = df.count()

        print("Path:", path)
        print("Records:", total)
        print("Expected records:", EXPECTED_RECORDS)
        print("Columns:", df.columns)

        print("\nSCHEMA")
        df.printSchema()

        if "prediction" in df.columns:

            invalid_condition = (
                col("prediction").isNull() |
                isnan(col("prediction"))
            )

            invalid = df.filter(invalid_condition).count()

            print("\nPREDICTION VALIDATION")
            print("Invalid predictions:", invalid)

            df.select("prediction").summary(
                "min", "max", "mean"
            ).show()

            print("SAMPLE PREDICTIONS")
            df.select("prediction").show(5, truncate=False)

        else:
            invalid = -1
            print("\nNo prediction column found.")

        key_columns = [
            c for c in
            ["pickup_date", "pickup_hour", "PULocationID"]
            if c in df.columns
        ]

        if key_columns:
            unique_keys = (
                df.select(*key_columns)
                .dropDuplicates()
                .count()
            )

            print("\nRECORD KEY VALIDATION")
            print("Key columns:", key_columns)
            print("Unique keys:", unique_keys)
            print("Duplicate-key records:", total - unique_keys)

        if total == EXPECTED_RECORDS and invalid == 0:
            print("\nSTATUS: PASS")
            passed += 1
        else:
            print("\nSTATUS: REVIEW")
            failed += 1

    except Exception as e:
        print("\nSTATUS: FAILED")
        print("ERROR:", str(e)[:1000])
        failed += 1

print("\n========== FINAL AUDIT SUMMARY ==========")
print("Datasets inspected:", len(DATASETS))
print("Passed:", passed)
print("Failed / requiring review:", failed)
print("=========================================")

spark.stop()
