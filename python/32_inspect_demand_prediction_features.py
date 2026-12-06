
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("UrbanPulse-Demand-Feature-Inspection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

path = (
    "dataset/processed/final_features/"
    "pickup_demand_final_features.parquet"
)

df = spark.read.parquet(path)

print("\n========== URBANPULSE ==========")
print("PHASE 6: DEMAND FEATURE INSPECTION")
print("================================\n")

print("TOTAL ROWS:", df.count())
print("TOTAL COLUMNS:", len(df.columns))

print("\n1. COMPLETE SCHEMA")
df.printSchema()

print("\n2. COLUMN NAMES")
for i, column in enumerate(df.columns, 1):
    print(f"{i}. {column}")

print("\n3. SAMPLE RECORDS")
df.show(5, truncate=False)

print("\n4. NUMERIC COLUMN SUMMARY")
df.describe().show(truncate=False)

spark.stop()

print("\nFEATURE INSPECTION COMPLETED.")
