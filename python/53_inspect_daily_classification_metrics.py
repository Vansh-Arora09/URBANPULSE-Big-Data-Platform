
from pyspark.sql import SparkSession

BASE_PATH = (
    "results/machine_learning/classification/"
    "final_classification_leaderboard/daily"
)

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Daily_Classification_Inspection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\n========== URBANPULSE ==========")
print("PHASE 8: DAILY CLASSIFICATION METRICS INSPECTION")
print("===============================================\n")

df = spark.read.parquet(BASE_PATH)

print("1. DATASET SCHEMA")
df.printSchema()

print("\n2. TOTAL RECORDS")
print(df.count())

print("\n3. AVAILABLE COLUMNS")
print(df.columns)

print("\n4. SAMPLE RECORDS")
df.show(30, truncate=False)

print("\n5. DISTINCT MODELS")
if "model" in df.columns:
    df.select("model").distinct().show(truncate=False)

print("\n6. DISTINCT DATES")
if "pickup_date" in df.columns:
    df.select("pickup_date").distinct().orderBy("pickup_date").show(30, False)
elif "date" in df.columns:
    df.select("date").distinct().orderBy("date").show(30, False)

spark.stop()
