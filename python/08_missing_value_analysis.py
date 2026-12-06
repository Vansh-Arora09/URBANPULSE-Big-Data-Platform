
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# --------------------------------------------------
# URBANPULSE
# PHASE 2: MISSING VALUE ANALYSIS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "september_quality_flags.parquet"
)

spark = (
    SparkSession.builder
    .appName("URBANPULSE_MissingValueAnalysis")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\n========== URBANPULSE ==========")
print("PHASE 2: MISSING VALUE ANALYSIS")
print("================================")

# 1. Load the September dataset
df = spark.read.parquet(str(INPUT_PATH))

total_records = df.count()

print("\n1. DATASET OVERVIEW")
print("------------------")
print("Total records:", total_records)


# 2. Original dataset columns
original_columns = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
    "Airport_fee",
    "cbd_congestion_fee",
    "request_source"
]


# 3. Missing values in every original column
print("\n2. COLUMN-WISE MISSING VALUE ANALYSIS")
print("-----------------------------------")

null_expressions = [
    F.sum(
        F.when(F.col(column).isNull(), 1).otherwise(0)
    ).alias(column)
    for column in original_columns
]

null_result = df.agg(*null_expressions).first()

print(f"{'Column':<30} {'Missing':>12} {'Percentage':>12}")
print("-" * 56)

for column in original_columns:

    missing_count = null_result[column]

    percentage = (
        missing_count / total_records * 100
    )

    print(
        f"{column:<30} "
        f"{missing_count:>12,} "
        f"{percentage:>11.2f}%"
    )


# 4. Investigate missing-value combinations
print("\n3. MISSING VALUE CO-OCCURRENCE")
print("-----------------------------")

nullable_columns = [
    "passenger_count",
    "RatecodeID",
    "store_and_fwd_flag",
    "congestion_surcharge",
    "Airport_fee",
    "request_source"
]

missing_pattern = F.concat_ws(
    ", ",
    *[
        F.when(
            F.col(column).isNull(),
            F.lit(column)
        )
        for column in nullable_columns
    ]
)

df_patterns = df.withColumn(
    "missing_columns",
    F.when(
        missing_pattern == "",
        F.lit("No missing values")
    ).otherwise(missing_pattern)
)

pattern_result = (
    df_patterns
    .groupBy("missing_columns")
    .count()
    .orderBy(F.desc("count"))
)

pattern_result.show(20, False)


# 5. Missing versus available passenger information
print("\n4. PASSENGER COUNT MISSINGNESS")
print("-----------------------------")

df.groupBy(
    F.when(
        F.col("passenger_count").isNull(),
        "Missing"
    ).otherwise("Available").alias("passenger_count_status")
).count().show()


# 6. Missing versus available rate code
print("\n5. RATECODE ID MISSINGNESS")
print("-------------------------")

df.groupBy(
    F.when(
        F.col("RatecodeID").isNull(),
        "Missing"
    ).otherwise("Available").alias("ratecode_status")
).count().show()


# 7. Available categorical values
print("\n6. AVAILABLE STORE AND FORWARD VALUES")
print("-----------------------------------")

df.groupBy("store_and_fwd_flag").count().show()

print("\n7. AVAILABLE REQUEST SOURCE VALUES")
print("--------------------------------")

df.groupBy("request_source").count().show(20, False)


# 8. Final message
print("\n================================")
print("MISSING VALUE ANALYSIS COMPLETED")
print("ANALYSIS ONLY - NO DATA MODIFIED")
print("================================")

spark.stop()
