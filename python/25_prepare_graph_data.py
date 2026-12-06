
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("URBANPULSE_Graph_Data_Preparation")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

route_path = "results/analytics/route_flow/zone_to_zone_routes"
lookup_path = "dataset/raw/taxi_zone_lookup.csv"

output_base = "dataset/processed/graphx"
vertex_path = output_base + "/vertices"
edge_path = output_base + "/edges"

print("\n========== URBANPULSE ==========")
print("PHASE 5: GRAPH DATA PREPARATION")
print("================================")

# --------------------------------------------------
# 1. LOAD SOURCE DATA
# --------------------------------------------------

routes = spark.read.parquet(route_path)

zones = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(lookup_path)
)

print("\n1. SOURCE DATA")
print("Route records:", routes.count())
print("Official taxi zones:", zones.count())

# --------------------------------------------------
# 2. PREPARE GRAPH VERTICES
# --------------------------------------------------

print("\n2. PREPARING GRAPH VERTICES")

vertices = (
    zones
    .select(
        F.col("LocationID").cast("long").alias("id"),
        F.col("Zone").alias("zone_name"),
        F.col("Borough").alias("borough"),
        F.col("service_zone")
    )
)

# --------------------------------------------------
# 3. PREPARE GRAPH EDGES
# --------------------------------------------------

print("\n3. PREPARING GRAPH EDGES")

edges = (
    routes
    .select(
        F.col("PULocationID").cast("long").alias("src"),
        F.col("DOLocationID").cast("long").alias("dst"),
        F.col("total_trips").cast("long").alias("trip_count"),
        F.col("average_distance").cast("double"),
        F.col("average_duration").cast("double"),
        F.col("average_trip_amount").cast("double")
    )
)

# --------------------------------------------------
# 4. VALIDATE VERTICES
# --------------------------------------------------

print("\n4. VERTEX VALIDATION")

vertex_count = vertices.count()
distinct_vertex_ids = vertices.select("id").distinct().count()

null_vertex_ids = vertices.filter(
    F.col("id").isNull()
).count()

duplicate_vertex_ids = vertex_count - distinct_vertex_ids

print("Total vertices:", vertex_count)
print("Distinct vertex IDs:", distinct_vertex_ids)
print("Null vertex IDs:", null_vertex_ids)
print("Duplicate vertex IDs:", duplicate_vertex_ids)

# --------------------------------------------------
# 5. VALIDATE EDGES
# --------------------------------------------------

print("\n5. EDGE VALIDATION")

edge_count = edges.count()

null_edge_ids = edges.filter(
    F.col("src").isNull() | F.col("dst").isNull()
).count()

invalid_trip_counts = edges.filter(
    F.col("trip_count").isNull() |
    (F.col("trip_count") <= 0)
).count()

null_edge_attributes = edges.filter(
    F.col("average_distance").isNull() |
    F.col("average_duration").isNull() |
    F.col("average_trip_amount").isNull()
).count()

duplicate_edges = (
    edge_count -
    edges.select("src", "dst").distinct().count()
)

print("Total edges:", edge_count)
print("Null source/destination IDs:", null_edge_ids)
print("Invalid trip counts:", invalid_trip_counts)
print("Edges with null average attributes:", null_edge_attributes)
print("Duplicate directed edges:", duplicate_edges)

# --------------------------------------------------
# 6. CHECK EDGE-VERTEX CONNECTIVITY
# --------------------------------------------------

print("\n6. EDGE-VERTEX CONNECTIVITY")

vertex_ids = vertices.select("id").distinct()

unknown_sources = (
    edges.select(F.col("src").alias("id"))
    .distinct()
    .join(vertex_ids, "id", "left_anti")
    .count()
)

unknown_destinations = (
    edges.select(F.col("dst").alias("id"))
    .distinct()
    .join(vertex_ids, "id", "left_anti")
    .count()
)

print("Unknown source vertices:", unknown_sources)
print("Unknown destination vertices:", unknown_destinations)

# --------------------------------------------------
# 7. VALIDATION SUMMARY
# --------------------------------------------------

checks = {
    "Vertex count matches official lookup": vertex_count == 265,
    "No null vertex IDs": null_vertex_ids == 0,
    "No duplicate vertex IDs": duplicate_vertex_ids == 0,
    "No null edge IDs": null_edge_ids == 0,
    "All trip counts are positive": invalid_trip_counts == 0,
    "No null edge attributes": null_edge_attributes == 0,
    "No duplicate directed edges": duplicate_edges == 0,
    "All source IDs exist": unknown_sources == 0,
    "All destination IDs exist": unknown_destinations == 0
}

print("\n7. FINAL VALIDATION")

passed = 0
failed = 0

for name, result in checks.items():
    status = "PASS" if result else "FAIL"
    print(f"{status}: {name}")

    if result:
        passed += 1
    else:
        failed += 1

print("\nChecks passed:", passed)
print("Checks failed:", failed)

if failed > 0:
    raise ValueError(
        "Graph data validation failed. Output files were not saved."
    )

# --------------------------------------------------
# 8. SAVE GRAPH DATA
# --------------------------------------------------

print("\n8. SAVING GRAPH DATA")

vertices.write.mode("errorifexists").parquet(vertex_path)

edges.write.mode("errorifexists").parquet(edge_path)

print("\nVertices saved:", vertex_path)
print("Edges saved:", edge_path)

# --------------------------------------------------
# 9. READ-BACK VALIDATION
# --------------------------------------------------

print("\n9. READ-BACK VALIDATION")

saved_vertices = spark.read.parquet(vertex_path)
saved_edges = spark.read.parquet(edge_path)

saved_vertex_count = saved_vertices.count()
saved_edge_count = saved_edges.count()

print("Saved vertices:", saved_vertex_count)
print("Saved edges:", saved_edge_count)

if saved_vertex_count != vertex_count:
    raise ValueError("Vertex read-back count mismatch.")

if saved_edge_count != edge_count:
    raise ValueError("Edge read-back count mismatch.")

print("\n================================")
print("GRAPH DATA PREPARATION COMPLETE")
print("================================")

spark.stop()
