
import os
from pyspark.sql import SparkSession

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Model_Dataset_Inspection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

datasets = {
    "TRAINING": "dataset/processed/demand_prediction/model_datasets/training",
    "TESTING": "dataset/processed/demand_prediction/model_datasets/testing"
}

print("\n========== URBANPULSE ==========")
print("MODEL DATASET INSPECTION")
print("================================")

for name, relative_path in datasets.items():

    path = os.path.join(BASE_DIR, relative_path)

    print(f"\n{'=' * 15} {name} DATASET {'=' * 15}")

    df = spark.read.parquet(path)

    print(f"Record count: {df.count()}")
    print(f"Column count: {len(df.columns)}")

    print("\nSCHEMA:")
    df.printSchema()

    print("\nCOLUMN NAMES:")
    print(df.columns)

    print("\nSAMPLE RECORDS:")
    df.show(5, truncate=False)

    print("\nNULL COUNTS:")
    from pyspark.sql.functions import col, sum as spark_sum, when

    null_counts = df.select([
        spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
        for c in df.columns
    ])

    null_counts.show(truncate=False)

print("\n========== INSPECTION COMPLETE ==========")

spark.stop()
