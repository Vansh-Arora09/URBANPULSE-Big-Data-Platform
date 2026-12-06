
from pyspark.sql import SparkSession

# ============================================================
# URBANPULSE
# PHASE 6: MODEL FEATURE INSPECTION
# ============================================================

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Model_Feature_Inspection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

INPUT_PATH = (
    "dataset/processed/demand_prediction/zone_hourly_demand"
)

print("\n========== URBANPULSE ==========")
print("PHASE 6: MODEL FEATURE INSPECTION")
print("================================\n")

df = spark.read.parquet(INPUT_PATH)

print("1. COMPLETE DATASET SCHEMA")
df.printSchema()

print("\n2. AVAILABLE COLUMN NAMES")
for index, column in enumerate(df.columns, start=1):
    print(f"{index:02d}. {column}")

print("\n3. SAMPLE MODEL RECORDS")
df.select(
    "pickup_date",
    "pickup_count",
    "PULocationID",
    "previous_hour_demand",
    "previous_day_demand"
).show(10, truncate=False)

print("\n4. DATASET DIMENSIONS")
print("Total records:", df.count())
print("Total columns:", len(df.columns))

print("\nMODEL FEATURE INSPECTION COMPLETED.")

spark.stop()
