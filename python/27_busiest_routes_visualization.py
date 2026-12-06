
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyvis.network import Network
import networkx as nx
import os

# ==========================================
# URBANPULSE
# PHASE 5: BUSIEST ROUTES VISUALIZATION
# ==========================================

print("\n========== URBANPULSE ==========")
print("PHASE 5: BUSIEST ROUTES VISUALIZATION")
print("====================================")

# 1. INITIALIZE SPARK

spark = (
    SparkSession.builder
    .appName("UrbanPulseBusiestRoutesVisualization")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. LOAD GRAPH DATA

vertices = spark.read.parquet("dataset/processed/graphx/vertices")
edges = spark.read.parquet("dataset/processed/graphx/edges")

print("\n1. GRAPH DATA LOADED")
print("Total zones:", vertices.count())
print("Total directed routes:", edges.count())

# 3. IDENTIFY TOP 50 ROUTES

print("\n2. IDENTIFYING TOP 50 BUSIEST ROUTES")

top_routes = (
    edges
    .orderBy(F.desc("trip_count"))
    .limit(50)
    .collect()
)

selected_ids = set()

for route in top_routes:
    selected_ids.add(int(route["src"]))
    selected_ids.add(int(route["dst"]))

print("Selected routes:", len(top_routes))
print("Zones involved:", len(selected_ids))

# 4. CALCULATE OVERALL ZONE TRIP VOLUMES

outgoing = (
    edges.groupBy("src")
    .agg(F.sum("trip_count").alias("outgoing_trips"))
    .withColumnRenamed("src", "id")
)

vertex_data = (
    vertices
    .join(outgoing, "id", "left")
    .fillna(0, subset=["outgoing_trips"])
    .filter(F.col("id").isin(list(selected_ids)))
)

# 5. BUILD NETWORKX GRAPH

print("\n3. BUILDING BUSIEST ROUTES GRAPH")

G = nx.DiGraph()

for row in vertex_data.collect():
    G.add_node(
        int(row["id"]),
        label=row["zone_name"],
        borough=row["borough"],
        outgoing_trips=int(row["outgoing_trips"])
    )

for route in top_routes:
    G.add_edge(
        int(route["src"]),
        int(route["dst"]),
        trip_count=int(route["trip_count"]),
        average_distance=float(route["average_distance"]),
        average_duration=float(route["average_duration"]),
        average_trip_amount=float(route["average_trip_amount"])
    )

print("NetworkX nodes:", G.number_of_nodes())
print("NetworkX edges:", G.number_of_edges())

# 6. GENERATE INTERACTIVE VISUALIZATION

print("\n4. GENERATING INTERACTIVE VISUALIZATION")

net = Network(
    height="850px",
    width="100%",
    directed=True,
    bgcolor="#111827",
    font_color="white",
    notebook=False
)

net.barnes_hut(
    gravity=-30000,
    central_gravity=0.3,
    spring_length=220,
    spring_strength=0.02,
    damping=0.09
)

# Borough-based node colours

borough_colors = {
    "Manhattan": "#38BDF8",
    "Queens": "#F59E0B",
    "Brooklyn": "#34D399",
    "Bronx": "#F472B6",
    "Staten Island": "#A78BFA",
    "EWR": "#F87171",
    "N/A": "#9CA3AF"
}

for node_id, data in G.nodes(data=True):

    volume = data["outgoing_trips"]

    net.add_node(
        node_id,
        label=data["label"],
        title=(
            f"Zone: {data['label']}<br>"
            f"Borough: {data['borough']}<br>"
            f"Total outgoing trips: {volume:,}"
        ),
        size=15 + min(volume / 10000, 30),
        color=borough_colors.get(data["borough"], "#CBD5E1")
    )

for source, target, data in G.edges(data=True):

    trips = data["trip_count"]

    net.add_edge(
        source,
        target,
        width=2 + min(trips / 3000, 10),
        title=(
            f"Trips: {trips:,}<br>"
            f"Average distance: {data['average_distance']:.2f} miles<br>"
            f"Average duration: {data['average_duration']:.2f} minutes<br>"
            f"Average trip amount: ${data['average_trip_amount']:.2f}"
        ),
        arrows="to"
    )

# 7. SAVE VISUALIZATION

output_dir = "results/visualizations"
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(
    output_dir,
    "urbanpulse_busiest_routes.html"
)

net.write_html(output_file)

print("\n5. VISUALIZATION SAVED")
print("File:", output_file)

# 8. VALIDATION

print("\n6. VISUALIZATION VALIDATION")

print("Expected routes: 50")
print("Displayed routes:", G.number_of_edges())
print("Displayed zones:", G.number_of_nodes())

if G.number_of_edges() == 50 and G.number_of_nodes() == len(selected_ids):
    print("PASS: Busiest routes visualization generated successfully")
else:
    print("FAIL: Visualization validation failed")

spark.stop()

print("\n====================================")
print("BUSIEST ROUTES VISUALIZATION COMPLETE")
print("====================================")
