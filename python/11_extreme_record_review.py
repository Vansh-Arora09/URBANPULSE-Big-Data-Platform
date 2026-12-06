from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ==========================================
# URBANPULSE
# PHASE 2: EXTREME RECORD INVESTIGATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "dataset"
    / "processed"
    / "september_quality_flags.parquet"
)


# Start Spark
spark = (
    SparkSession.builder
    .appName("UrbanPulse_Extreme_Record_Review")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# Load the dataset
df = spark.read.parquet(str(INPUT_PATH))

print("\n========== URBANPULSE ==========")
print("PHASE 2: EXTREME RECORD INVESTIGATION")
print("================================")


# Helper function to display records
def review_records(title, filtered_df, sort_column, ascending=False):

    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    count = filtered_df.count()

    print("Total matching records:", count)

    if count > 0:
        filtered_df.orderBy(
            F.col(sort_column).asc()
            if ascending
            else F.col(sort_column).desc()
        ).show(200, False)
    else:
        print("No matching records found.")


# ==========================================
# 1. TRIPS WITH DISTANCE ABOVE 100 MILES
# ==========================================

distance_columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "trip_duration_seconds",
    "fare_amount",
    "total_amount",
    "PULocationID",
    "DOLocationID",
    "payment_type"
]

review_records(
    "1. TRIPS WITH DISTANCE ABOVE 100 MILES",
    df.filter(F.col("trip_distance") > 100)
    .select(*distance_columns),
    "trip_distance"
)


# ==========================================
# 2. TRIPS WITH FARE ABOVE $500
# ==========================================

fare_columns = [
    "tpep_pickup_datetime",
    "trip_distance",
    "trip_duration_seconds",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "payment_type"
]

review_records(
    "2. TRIPS WITH FARE ABOVE $500",
    df.filter(F.col("fare_amount") > 500)
    .select(*fare_columns),
    "fare_amount"
)


# ==========================================
# 3. TRIPS WITH TOTAL AMOUNT ABOVE $500
# ==========================================

total_columns = [
    "tpep_pickup_datetime",
    "trip_distance",
    "trip_duration_seconds",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "payment_type"
]

review_records(
    "3. TRIPS WITH TOTAL AMOUNT ABOVE $500",
    df.filter(F.col("total_amount") > 500)
    .select(*total_columns),
    "total_amount"
)


# ==========================================
# 4. TRIPS WITH DURATION ABOVE 24 HOURS
# ==========================================

duration_columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "trip_duration_seconds",
    "fare_amount",
    "total_amount",
    "PULocationID",
    "DOLocationID"
]

review_records(
    "4. TRIPS WITH DURATION ABOVE 24 HOURS",
    df.filter(F.col("trip_duration_seconds") > 86400)
    .select(*duration_columns),
    "trip_duration_seconds"
)


# ==========================================
# 5. TRIPS WITH NEGATIVE TIP AMOUNTS
# ==========================================

tip_columns = [
    "tpep_pickup_datetime",
    "trip_distance",
    "trip_duration_seconds",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "payment_type"
]

review_records(
    "5. TRIPS WITH NEGATIVE TIP AMOUNTS",
    df.filter(F.col("tip_amount") < 0)
    .select(*tip_columns),
    "tip_amount",
    ascending=True
)


print("\n================================")
print("EXTREME RECORD REVIEW COMPLETED")
print("No records were modified.")
print("================================")

spark.stop()