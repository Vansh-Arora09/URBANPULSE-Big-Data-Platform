
from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Graph_Input_Inspection")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

route_path = "results/analytics/route_flow/zone_to_zone_routes"
lookup_path = "dataset/raw/taxi_zone_lookup.csv"

print("\n========== URBANPULSE ==========")
print("PHASE 5: GRAPH INPUT INSPECTION")
print("================================")

# 1. Inspect zone-to-zone route data
print("\n1. ZONE-TO-ZONE ROUTE DATA")

routes = spark.read.parquet(route_path)

print("\nRoute schema:")
routes.printSchema()

print("\nTotal route records:", routes.count())

print("\nSample route records:")
routes.show(10, truncate=False)

# 2. Inspect official taxi zone lookup
print("\n2. TAXI ZONE LOOKUP DATA")

zones = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(lookup_path)
)

print("\nZone lookup schema:")
zones.printSchema()

print("\nTotal zone records:", zones.count())

print("\nSample zone records:")
zones.show(10, truncate=False)

# 3. Check pickup and drop-off zone identifiers
print("\n3. GRAPH CONNECTIVITY CHECK")

print(
    "Distinct pickup zones:",
    routes.select("PULocationID").distinct().count()
)

print(
    "Distinct drop-off zones:",
    routes.select("DOLocationID").distinct().count()
)

print(
    "Distinct route pairs:",
    routes.select("PULocationID", "DOLocationID")
    .distinct()
    .count()
)

print("\n================================")
print("GRAPH INPUT INSPECTION COMPLETE")
print("================================")

spark.stop()
