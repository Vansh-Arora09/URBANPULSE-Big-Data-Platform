
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ============================================
# URBANPULSE
# PHASE 2.2: STATISTICAL OUTLIER DETECTION
# ============================================

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Outlier_Detection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# --------------------------------------------
# 1. LOAD DATA
# --------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "september_quality_flags.parquet"
)

df = spark.read.parquet(str(INPUT_PATH))

total_records = df.count()

print("\n========== URBANPULSE ==========")
print("PHASE 2.2: STATISTICAL OUTLIER DETECTION")
print("================================")

print(f"\nTotal records: {total_records:,}")

# --------------------------------------------
# 2. NUMERICAL COLUMNS
# --------------------------------------------

numerical_columns = [
    "passenger_count",
    "trip_distance",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "extra",
    "mta_tax",
    "tolls_amount",
    "improvement_surcharge",
    "congestion_surcharge",
    "Airport_fee",
    "cbd_congestion_fee",
    "trip_duration_seconds"
]

# --------------------------------------------
# 3. PERCENTILE ANALYSIS
# --------------------------------------------

print("\n1. NUMERICAL PERCENTILE ANALYSIS")
print("--------------------------------")

percentiles = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]

quantile_results = df.approxQuantile(
    numerical_columns,
    percentiles,
    0.01
)

for column, values in zip(
    numerical_columns,
    quantile_results
):
    print(f"\n{column}")

    if not values:
        print("No available numerical values")
        continue

    for percentile, value in zip(percentiles, values):
        print(f"  P{int(percentile * 100):02d}: {value:.4f}")

# --------------------------------------------
# 4. IQR OUTLIER DETECTION
# --------------------------------------------

print("\n\n2. IQR OUTLIER DETECTION")
print("------------------------")

outlier_conditions = []
outlier_summary = []

for column, values in zip(
    numerical_columns,
    quantile_results
):

    if not values:
        continue

    q1 = values[2]
    median = values[3]
    q3 = values[4]

    iqr = q3 - q1

    lower_bound = q1 - (1.5 * iqr)
    upper_bound = q3 + (1.5 * iqr)

    lower_condition = F.col(column) < lower_bound
    upper_condition = F.col(column) > upper_bound

    lower_count = F.sum(
        F.when(lower_condition, 1).otherwise(0)
    ).alias("lower_count")

    upper_count = F.sum(
        F.when(upper_condition, 1).otherwise(0)
    ).alias("upper_count")

    outlier_summary.append(
        (column, q1, median, q3, iqr,
         lower_bound, upper_bound)
    )

    outlier_conditions.extend([
        lower_count,
        upper_count
    ])

# Calculate all outlier counts together
outlier_counts = df.agg(*outlier_conditions).collect()[0]

print(
    f"\n{'Column':<28}"
    f"{'Lower Bound':>14}"
    f"{'Upper Bound':>14}"
    f"{'Low Outliers':>16}"
    f"{'High Outliers':>16}"
)

print("-" * 88)

for index, summary in enumerate(outlier_summary):

    (
        column,
        q1,
        median,
        q3,
        iqr,
        lower_bound,
        upper_bound
    ) = summary

    lower_count = outlier_counts[index * 2]
    upper_count = outlier_counts[index * 2 + 1]

    print(
        f"{column:<28}"
        f"{lower_bound:>14.3f}"
        f"{upper_bound:>14.3f}"
        f"{lower_count:>16,}"
        f"{upper_count:>16,}"
    )

# --------------------------------------------
# 5. COMPLETION
# --------------------------------------------

print("\n================================")
print("OUTLIER DETECTION COMPLETED")
print("ANALYSIS ONLY - NO DATA MODIFIED")
print("================================")

spark.stop()
