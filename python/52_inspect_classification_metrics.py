
from pyspark.sql import SparkSession

BASE_PATH = "results/machine_learning/classification/final_classification_leaderboard"

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Class_Metrics_Inspection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

path = f"{BASE_PATH}/class_metrics"

print("\n========== URBANPULSE ==========")
print("PHASE 8: CLASSIFICATION METRICS INSPECTION")
print("===========================================\n")

df = spark.read.parquet(path)

print("1. DATASET SCHEMA")
df.printSchema()

print("\n2. TOTAL RECORDS")
print(df.count())

print("\n3. AVAILABLE COLUMNS")
print(df.columns)

print("\n4. SAMPLE RECORDS")
df.show(20, truncate=False)

print("\n5. DISTINCT MODELS")
if "model" in df.columns:
    df.select("model").distinct().show(truncate=False)

spark.stop()
