from pyspark.sql import SparkSession

print("\n========== URBANPULSE ==========")
print("PHASE 9: FINAL REGRESSION PREDICTION AUDIT")
print("============================================\n")

spark = (
    SparkSession.builder
    .appName("URBANPULSE_FinalRegressionPredictionAudit")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

path = (
    "results/machine_learning/"
    "regression/final_regression_leaderboard/predictions"
)

df = spark.read.parquet(path)

print("\n1. DATASET SCHEMA")
df.printSchema()

print("\n2. RECORD COUNT")
print("Records:", df.count())

print("\n3. COLUMN NAMES")
print(df.columns)

print("\n4. SAMPLE RECORDS")
df.show(5, truncate=False)

print("\n========== AUDIT COMPLETED ==========")

spark.stop()