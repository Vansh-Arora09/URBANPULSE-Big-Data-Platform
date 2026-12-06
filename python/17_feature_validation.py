
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ============================================================
# URBANPULSE
# PHASE 3: FEATURE VALIDATION AND INSPECTION
# This script only validates data. It does not modify datasets.
# ============================================================

spark = SparkSession.builder \
    .appName("URBANPULSE_Feature_Validation") \
    .getOrCreate()

base = "dataset/processed/"

# ------------------------------------------------------------
# 1. READ INPUT AND ENGINEERED DATASETS
# ------------------------------------------------------------

pickup_input = spark.read.parquet(
    base + "pickup_demand_final.parquet"
)

trip_input = spark.read.parquet(
    base + "trip_duration_final.parquet"
)

time_features = spark.read.parquet(
    base + "pickup_demand_features.parquet"
)

trip_features = spark.read.parquet(
    base + "trip_features.parquet"
)

pickup_location = spark.read.parquet(
    base + "pickup_demand_location_features.parquet"
)

trip_location = spark.read.parquet(
    base + "trip_location_features.parquet"
)

lookup = spark.read.csv(
    "dataset/raw/taxi_zone_lookup.csv",
    header=True,
    inferSchema=True
)

checks = []


def validate(description, condition):
    status = "PASS" if condition else "FAIL"
    checks.append((description, condition))
    print(f"[{status}] {description}")


def count_invalid(df, condition):
    return df.filter(condition).count()


def null_counts(df, columns):
    expressions = [
        F.sum(
            F.when(F.col(c).isNull(), 1).otherwise(0)
        ).alias(c)
        for c in columns
    ]

    result = df.agg(*expressions).first().asDict()
    return {c: result[c] or 0 for c in columns}



def compare_flag_counts(source, target):

    source_flags = [
        c for c in source.columns if c.startswith("flag_")
    ]

    target_flags = [
        c for c in target.columns if c.startswith("flag_")
    ]

    # Both datasets should contain the same quality flags.
    if set(source_flags) != set(target_flags):
        return False

    source_types = {
        field.name: field.dataType.simpleString()
        for field in source.schema.fields
        if field.name in source_flags
    }

    target_types = {
        field.name: field.dataType.simpleString()
        for field in target.schema.fields
        if field.name in target_flags
    }

    # Flag data types should remain unchanged.
    if source_types != target_types:
        return False

    for column in source_flags:

        # Boolean flags use True; numeric flags use 1.
        if source_types[column] == "boolean":
            condition = F.col(column) == True
        else:
            condition = F.col(column) == 1

        source_count = (
            source
            .agg(
                F.sum(
                    F.when(condition, 1).otherwise(0)
                ).alias("flag_count")
            )
            .first()["flag_count"] or 0
        )

        target_count = (
            target
            .agg(
                F.sum(
                    F.when(condition, 1).otherwise(0)
                ).alias("flag_count")
            )
            .first()["flag_count"] or 0
        )

        if source_count != target_count:
            print(
                f"Flag mismatch: {column} | "
                f"Source: {source_count} | "
                f"Target: {target_count}"
            )
            return False

    return True

print("\n========== URBANPULSE ==========")
print("PHASE 3: FEATURE VALIDATION")
print("================================")


# ------------------------------------------------------------
# 2. RECORD COUNT VALIDATION
# ------------------------------------------------------------

print("\n1. RECORD COUNT VALIDATION")
print("--------------------------")

pickup_count = pickup_input.count()
trip_count = trip_input.count()

print("Pickup input records:", pickup_count)
print("Time feature records:", time_features.count())
print("Pickup location records:", pickup_location.count())

print("Trip input records:", trip_count)
print("Trip feature records:", trip_features.count())
print("Trip location records:", trip_location.count())

validate(
    "Time feature record count preserved",
    pickup_count == time_features.count()
)

validate(
    "Pickup location record count preserved",
    pickup_count == pickup_location.count()
)

validate(
    "Trip feature record count preserved",
    trip_count == trip_features.count()
)

validate(
    "Trip location record count preserved",
    trip_count == trip_location.count()
)


# ------------------------------------------------------------
# 3. TIME FEATURE VALIDATION
# ------------------------------------------------------------

print("\n2. TIME FEATURE VALIDATION")
print("--------------------------")

required_time_columns = [
    "pickup_date",
    "pickup_hour",
    "pickup_day",
    "pickup_month",
    "pickup_year",
    "pickup_day_of_week",
    "pickup_day_name",
    "is_weekend",
    "pickup_time_period",
    "is_peak_period"
]

validate(
    "All expected time features exist",
    all(c in time_features.columns for c in required_time_columns)
)

invalid_time = time_features.filter(
    F.col("pickup_date").isNull()
    | F.col("pickup_hour").isNull()
    | (~F.col("pickup_hour").between(0, 23))
    | (~F.col("pickup_day").between(1, 30))
    | (F.col("pickup_month") != 9)
    | (F.col("pickup_year") != 2026)
    | (~F.col("pickup_day_of_week").between(1, 7))
    | (~F.col("is_weekend").isin(0, 1))
    | (~F.col("is_peak_period").isin(0, 1))
    | F.col("pickup_time_period").isNull()
    | F.col("pickup_day_name").isNull()
)

validate(
    "Time features contain valid values",
    invalid_time.count() == 0
)

expected_weekend = F.when(
    F.dayofweek("tpep_pickup_datetime").isin(1, 7), 1
).otherwise(0)

weekend_mismatches = count_invalid(
    time_features,
    F.col("is_weekend") != expected_weekend
)

validate(
    "Weekend classification is consistent",
    weekend_mismatches == 0
)

expected_peak = F.when(
    F.col("pickup_hour").between(7, 10)
    | F.col("pickup_hour").between(16, 19),
    1
).otherwise(0)

peak_mismatches = count_invalid(
    time_features,
    F.col("is_peak_period") != expected_peak
)

validate(
    "Peak-period classification follows defined rules",
    peak_mismatches == 0
)

expected_period = (
    F.when(F.col("pickup_hour").between(0, 5), "Overnight")
    .when(F.col("pickup_hour").between(6, 9), "Morning")
    .when(F.col("pickup_hour").between(10, 15), "Midday")
    .when(F.col("pickup_hour").between(16, 19), "Evening")
    .otherwise("Night")
)

period_mismatches = count_invalid(
    time_features,
    F.col("pickup_time_period") != expected_period
)

validate(
    "Time-period classification follows defined rules",
    period_mismatches == 0
)


# ------------------------------------------------------------
# 4. TRIP FEATURE VALIDATION
# ------------------------------------------------------------

print("\n3. TRIP FEATURE VALIDATION")
print("--------------------------")

required_trip_columns = [
    "trip_duration_minutes",
    "average_speed_mph",
    "distance_category",
    "duration_category",
    "flag_speed_over_100_mph"
]

validate(
    "All expected trip features exist",
    all(c in trip_features.columns for c in required_trip_columns)
)

invalid_duration = count_invalid(
    trip_features,
    (F.col("trip_duration_seconds") <= 0)
    | (F.col("trip_duration_seconds") > 86400)
    | F.col("trip_duration_minutes").isNull()
)

validate(
    "Trip durations are within valid limits",
    invalid_duration == 0
)

duration_mismatches = count_invalid(
    trip_features,
    F.abs(
        F.col("trip_duration_minutes")
        - F.col("trip_duration_seconds") / 60.0
    ) > 0.000001
)

validate(
    "Duration minutes calculated correctly",
    duration_mismatches == 0
)

expected_speed = (
    F.col("trip_distance")
    / (F.col("trip_duration_seconds") / 3600.0)
)

speed_mismatches = count_invalid(
    trip_features,
    F.col("average_speed_mph").isNull()
    | (
        F.abs(F.col("average_speed_mph") - expected_speed)
        > 0.000001
    )
)

validate(
    "Average speed calculated correctly",
    speed_mismatches == 0
)

expected_distance_category = (
    F.when(F.col("trip_distance") <= 2, "Short")
    .when(F.col("trip_distance") <= 5, "Medium")
    .when(F.col("trip_distance") <= 15, "Long")
    .otherwise("Very Long")
)

distance_mismatches = count_invalid(
    trip_features,
    F.col("distance_category") != expected_distance_category
)

validate(
    "Distance categories follow defined rules",
    distance_mismatches == 0
)

expected_duration_category = (
    F.when(F.col("trip_duration_minutes") <= 10, "Quick")
    .when(F.col("trip_duration_minutes") <= 30, "Short")
    .when(F.col("trip_duration_minutes") <= 60, "Medium")
    .otherwise("Long")
)

duration_category_mismatches = count_invalid(
    trip_features,
    F.col("duration_category") != expected_duration_category
)

validate(
    "Duration categories follow defined rules",
    duration_category_mismatches == 0
)

expected_speed_flag = F.when(
    F.col("average_speed_mph") > 100, 1
).otherwise(0)

speed_flag_mismatches = count_invalid(
    trip_features,
    F.col("flag_speed_over_100_mph") != expected_speed_flag
)

validate(
    "Speed anomaly flag is consistent",
    speed_flag_mismatches == 0
)


# ------------------------------------------------------------
# 5. LOCATION FEATURE VALIDATION
# ------------------------------------------------------------

print("\n4. LOCATION FEATURE VALIDATION")
print("------------------------------")

location_columns = [
    "pickup_zone",
    "pickup_borough",
    "pickup_service_zone",
    "dropoff_zone",
    "dropoff_borough",
    "dropoff_service_zone"
]

validate(
    "Pickup location features exist",
    all(c in pickup_location.columns for c in location_columns)
)

validate(
    "Trip location features exist",
    all(c in trip_location.columns for c in location_columns)
)

location_nulls = sum(
    null_counts(pickup_location, location_columns).values()
)

trip_location_nulls = sum(
    null_counts(trip_location, location_columns).values()
)

validate(
    "Pickup location features contain no NULL values",
    location_nulls == 0
)

validate(
    "Trip location features contain no NULL values",
    trip_location_nulls == 0
)

# Validate the actual mapping against the reference lookup.

def check_location_mapping(df, dataset_name):

    data = df.alias("d")

    pickup_lookup = lookup.alias("pu")
    dropoff_lookup = lookup.alias("do")

    joined = (
        data
        .join(
            pickup_lookup,
            F.col("d.PULocationID") == F.col("pu.LocationID"),
            "left"
        )
        .join(
            dropoff_lookup,
            F.col("d.DOLocationID") == F.col("do.LocationID"),
            "left"
        )
    )

    mismatch = (
        ~F.col("d.pickup_zone").eqNullSafe(F.col("pu.Zone"))
        | ~F.col("d.pickup_borough").eqNullSafe(F.col("pu.Borough"))
        | ~F.col("d.pickup_service_zone").eqNullSafe(F.col("pu.service_zone"))
        | ~F.col("d.dropoff_zone").eqNullSafe(F.col("do.Zone"))
        | ~F.col("d.dropoff_borough").eqNullSafe(F.col("do.Borough"))
        | ~F.col("d.dropoff_service_zone").eqNullSafe(F.col("do.service_zone"))
    )

    mismatch_count = joined.filter(mismatch).count()

    print(
        dataset_name,
        "mapping mismatches:",
        mismatch_count
    )

    return mismatch_count == 0


validate(
    "Pickup demand location mappings are correct",
    check_location_mapping(pickup_location, "Pickup demand")
)

validate(
    "Trip location mappings are correct",
    check_location_mapping(trip_location, "Trip features")
)


# ------------------------------------------------------------
# 6. ORIGINAL DATA PRESERVATION
# ------------------------------------------------------------

print("\n5. DATA PRESERVATION VALIDATION")
print("-------------------------------")

important_columns = [
    "passenger_count",
    "RatecodeID",
    "store_and_fwd_flag",
    "congestion_surcharge",
    "Airport_fee",
    "request_source"
]

pickup_source_nulls = null_counts(
    pickup_input, important_columns
)

pickup_output_nulls = null_counts(
    pickup_location, important_columns
)

trip_source_nulls = null_counts(
    trip_input, important_columns
)

trip_output_nulls = null_counts(
    trip_location, important_columns
)

validate(
    "Pickup location dataset preserves original NULL values",
    pickup_source_nulls == pickup_output_nulls
)

validate(
    "Trip location dataset preserves original NULL values",
    trip_source_nulls == trip_output_nulls
)

validate(
    "Time feature dataset preserves quality flags",
    compare_flag_counts(pickup_input, time_features)
)

validate(
    "Trip feature dataset preserves quality flags",
    compare_flag_counts(trip_input, trip_features)
)

validate(
    "Pickup location dataset preserves quality flags",
    compare_flag_counts(pickup_input, pickup_location)
)

validate(
    "Trip location dataset preserves quality flags",
    compare_flag_counts(trip_input, trip_location)
)


# ------------------------------------------------------------
# 7. FINAL VALIDATION SUMMARY
# ------------------------------------------------------------

print("\n========================================")
print("FINAL FEATURE VALIDATION SUMMARY")
print("========================================")

passed = sum(1 for _, status in checks if status)
failed = len(checks) - passed

print("Total checks:", len(checks))
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nALL FEATURE VALIDATION CHECKS PASSED")
else:
    print("\nSOME VALIDATION CHECKS FAILED")
    print("Review the failed checks before proceeding.")

print("========================================")

spark.stop()
