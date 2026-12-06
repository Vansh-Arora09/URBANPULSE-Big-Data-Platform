from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("UrbanPulse-Revenue-Input-Inspection")
    .getOrCreate()
)

base_path = "results/analytics/revenue"

datasets = {
    "OVERALL REVENUE": f"{base_path}/overall_revenue",
    "BOROUGH REVENUE": f"{base_path}/borough_revenue",
    "ZONE REVENUE": f"{base_path}/zone_revenue",
    "HOURLY REVENUE": f"{base_path}/hourly_revenue"
}

for name, path in datasets.items():

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    df = spark.read.parquet(path)

    print("\nSCHEMA:")
    df.printSchema()

    print("\nRECORD COUNT:")
    print(df.count())

    print("\nSAMPLE RECORDS:")
    df.show(10, truncate=False)

spark.stop()