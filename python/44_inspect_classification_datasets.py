
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count

print("\n========== URBANPULSE ==========")
print("PHASE 7: CLASSIFICATION DATASET INSPECTION")
print("============================================\n")

spark = (
    SparkSession.builder
    .appName("URBANPULSE_ClassificationInspection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

BASE = "dataset/processed/demand_prediction/model_datasets"

train = spark.read.parquet(f"{BASE}/training")
test = spark.read.parquet(f"{BASE}/testing")

print("1. TRAINING DATASET")
print("Records:", train.count())
train.printSchema()

print("\n2. TESTING DATASET")
print("Records:", test.count())
test.printSchema()

print("\n3. TRAINING COLUMNS")
print(train.columns)

print("\n4. TESTING COLUMNS")
print(test.columns)

if "demand_level" in train.columns and "demand_level" in test.columns:

    print("\n5. TRAINING CLASS DISTRIBUTION")

    train.groupBy("demand_level").agg(
        count("*").alias("records")
    ).orderBy("demand_level").show()

    print("\n6. TESTING CLASS DISTRIBUTION")

    test.groupBy("demand_level").agg(
        count("*").alias("records")
    ).orderBy("demand_level").show()

else:
    print("\nWARNING: demand_level column is missing.")
    print("We will prepare the classification labels before training.")

print("\nCLASSIFICATION DATASET INSPECTION COMPLETED.")

spark.stop()
