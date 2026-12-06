
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyvis.network import Network
import networkx as nx
import os

# ==========================================
# URBANPULSE
# PHASE 5: GRAPH NETWORK VISUALIZATION
# ==========================================

print("\n========== URBANPULSE ==========")
print("PHASE 5: GRAPH NETWORK VISUALIZATION")
print("====================================")

# 1. INITIALIZE SPARK

spark = (
    SparkSession.builder
    .appName("UrbanPulseGraphVisualization")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. LOAD GRAPH DATA

vertex_path = "dataset/processed/graphx/vertices"
edge_path = "dataset/processed/graphx/edges"

vertices = spark.read.parquet(vertex_path)
edges = spark.read.parquet(edge_path)

print("\n1. GRAPH DATA LOADED")

print("Total vertices:", vertices.count())
print("Total edges:", edges.count())

# 3. CALCULATE ZONE-LEVEL TRIP VOLUMES

outgoing = (
    edges.groupBy("src")
    .agg(F.sum("trip_count").alias("outgoing_trips"))
    .withColumnRenamed("src", "id")
)

incoming = (
    edges.groupBy("dst")
    .agg(F.sum("trip_count").alias("incoming_trips"))
    .withColumnRenamed("dst", "id")
)

vertex_data = (
    vertices
    .join(outgoing, "id", "left")
    .join(incoming, "id", "left")
    .fillna(0, subset=["outgoing_trips", "incoming_trips"])
)

# 4. BUILD NETWORKX GRAPH

print("\n2. BUILDING NETWORKX GRAPH")

G = nx.DiGraph()

for row in vertex_data.collect():
    G.add_node(
        int(row["id"]),
        label=row["zone_name"],
        borough=row["borough"],
        service_zone=row["service_zone"],
        outgoing_trips=int(row["outgoing_trips"]),
        incoming_trips=int(row["incoming_trips"])
    )

for row in edges.collect():
    G.add_edge(
        int(row["src"]),
        int(row["dst"]),
        trip_count=int(row["trip_count"]),
        average_distance=float(row["average_distance"]),
        average_duration=float(row["average_duration"]),
        average_trip_amount=float(row["average_trip_amount"])
    )

print("NetworkX nodes:", G.number_of_nodes())
print("NetworkX edges:", G.number_of_edges())

# 5. SELECT TOP ROUTES FOR A READABLE OVERVIEW

print("\n3. SELECTING IMPORTANT ROUTES")

top_edges = sorted(
    G.edges(data=True),
    key=lambda item: item[2]["trip_count"],
    reverse=True
)[:500]

overview_graph = nx.DiGraph()
overview_graph.add_nodes_from(G.nodes(data=True))
overview_graph.add_edges_from(top_edges)

print("Overview nodes:", overview_graph.number_of_nodes())
print("Overview edges:", overview_graph.number_of_edges())

# 6. CREATE OUTPUT DIRECTORY

output_dir = "results/visualizations"
os.makedirs(output_dir, exist_ok=True)

# 7. GENERATE INTERACTIVE NETWORK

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
    gravity=-25000,
    central_gravity=0.25,
    spring_length=180,
    spring_strength=0.01,
    damping=0.09
)

for node_id, data in overview_graph.nodes(data=True):

    volume = data["outgoing_trips"]

    net.add_node(
        node_id,
        label=data["label"],
        title=(
            f"Zone: {data['label']}<br>"
            f"Borough: {data['borough']}<br>"
            f"Outgoing trips: {volume:,}<br>"
            f"Incoming trips: {data['incoming_trips']:,}"
        ),
        size=10 + min(volume / 5000, 35),
        color="#38BDF8"
    )

for source, target, data in overview_graph.edges(data=True):

    trips = data["trip_count"]

    net.add_edge(
        source,
        target,
        value=trips,
        title=(
            f"Trips: {trips:,}<br>"
            f"Average distance: {data['average_distance']:.2f} miles<br>"
            f"Average duration: {data['average_duration']:.2f} minutes<br>"
            f"Average amount: ${data['average_trip_amount']:.2f}"
        ),
        arrows="to"
    )

# 8. SAVE HTML

output_file = os.path.join(
    output_dir,
    "urbanpulse_overall_network.html"
)

net.write_html(output_file)

print("\n5. VISUALIZATION SAVED")
print("File:", output_file)

# 9. FINAL VALIDATION

print("\n6. VISUALIZATION VALIDATION")

print("Original graph nodes:", G.number_of_nodes())
print("Original graph edges:", G.number_of_edges())
print("Displayed nodes:", overview_graph.number_of_nodes())
print("Displayed edges:", overview_graph.number_of_edges())

if (
    G.number_of_nodes() == 265
    and G.number_of_edges() == 35992
    and overview_graph.number_of_nodes() == 265
    and overview_graph.number_of_edges() == 500
    and os.path.exists(output_file)
):
    print("PASS: Network visualization generated successfully")
else:
    print("FAIL: Visualization validation failed")

spark.stop()

print("\n====================================")
print("GRAPH VISUALIZATION COMPLETE")
print("====================================")
