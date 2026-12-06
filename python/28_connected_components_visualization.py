
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyvis.network import Network
import networkx as nx
import os

# ==========================================
# URBANPULSE
# PHASE 5: CONNECTED COMPONENTS VISUALIZATION
# ==========================================

print("\n========== URBANPULSE ==========")
print("PHASE 5: CONNECTED COMPONENTS VISUALIZATION")
print("============================================")

# 1. INITIALIZE SPARK

spark = (
    SparkSession.builder
    .appName("UrbanPulseConnectedComponentsVisualization")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. LOAD COMPLETE GRAPH DATA

vertices = spark.read.parquet("dataset/processed/graphx/vertices")
edges = spark.read.parquet("dataset/processed/graphx/edges")

total_vertices = vertices.count()
total_edges = edges.count()

print("\n1. GRAPH DATA LOADED")
print("Total zones:", total_vertices)
print("Total directed routes:", total_edges)

# 3. BUILD COMPLETE DIRECTED NETWORK

print("\n2. BUILDING COMPLETE NETWORK")

G = nx.DiGraph()

vertex_rows = vertices.collect()

for row in vertex_rows:
    G.add_node(
        int(row["id"]),
        zone_name=row["zone_name"],
        borough=row["borough"],
        service_zone=row["service_zone"]
    )

edge_rows = edges.select("src", "dst").collect()

for row in edge_rows:
    G.add_edge(int(row["src"]), int(row["dst"]))

print("NetworkX nodes:", G.number_of_nodes())
print("NetworkX edges:", G.number_of_edges())

# 4. IDENTIFY WEAKLY CONNECTED COMPONENTS

print("\n3. IDENTIFYING CONNECTED COMPONENTS")

components = list(nx.weakly_connected_components(G))
components.sort(key=len, reverse=True)

component_mapping = {}

for index, component in enumerate(components, start=1):
    for node_id in component:
        component_mapping[node_id] = index

print("Total connected components:", len(components))

for index, component in enumerate(components, start=1):
    print(f"Component {index}: {len(component)} zones")

# 5. VALIDATE COMPONENT MEMBERSHIP

assigned_zones = len(component_mapping)
isolated_zones = [
    node_id for node_id in G.nodes()
    if G.degree(node_id) == 0
]

print("\n4. CONNECTIVITY VALIDATION")
print("Total assigned zones:", assigned_zones)
print("Isolated zones:", sorted(isolated_zones))
print("Total component members:", sum(len(c) for c in components))

# 6. SELECT TOP 500 ROUTES FOR DISPLAY

print("\n5. SELECTING ROUTES FOR VISUALIZATION")

top_edges = (
    edges
    .orderBy(F.desc("trip_count"))
    .limit(500)
    .collect()
)

print("Routes selected for display:", len(top_edges))

# Calculate outgoing volume for node sizing

outgoing = (
    edges.groupBy("src")
    .agg(F.sum("trip_count").alias("outgoing_trips"))
    .withColumnRenamed("src", "id")
)

outgoing_map = {
    int(row["id"]): int(row["outgoing_trips"])
    for row in outgoing.collect()
}

# 7. CREATE INTERACTIVE VISUALIZATION

print("\n6. GENERATING INTERACTIVE VISUALIZATION")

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
    spring_length=180,
    spring_strength=0.02,
    damping=0.09
)

component_colors = [
    "#38BDF8",
    "#F59E0B",
    "#34D399",
    "#F472B6",
    "#A78BFA"
]

# Add all 265 zones

for node_id, data in G.nodes(data=True):

    component_id = component_mapping[node_id]
    component_size = len(components[component_id - 1])
    volume = outgoing_map.get(node_id, 0)

    color = component_colors[(component_id - 1) % len(component_colors)]

    net.add_node(
        node_id,
        label=data["zone_name"],
        title=(
            f"Zone: {data['zone_name']}<br>"
            f"Borough: {data['borough']}<br>"
            f"Component: {component_id}<br>"
            f"Component size: {component_size}<br>"
            f"Outgoing trips: {volume:,}"
        ),
        color=color,
        size=12 + min(volume / 12000, 25)
    )

# Add only the 500 busiest routes for readability

for row in top_edges:

    source = int(row["src"])
    target = int(row["dst"])

    net.add_edge(
        source,
        target,
        title=f"Trip count: {int(row['trip_count']):,}",
        width=1 + min(int(row["trip_count"]) / 4000, 8),
        arrows="to"
    )

# 8. SAVE HTML FILE

output_dir = "results/visualizations"
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(
    output_dir,
    "urbanpulse_connected_components.html"
)

net.write_html(output_file)

print("\n7. VISUALIZATION SAVED")
print("File:", output_file)

# 9. FINAL VALIDATION

print("\n8. FINAL VALIDATION")

checks = {
    "All source zones included": G.number_of_nodes() == total_vertices,
    "All source routes used for component detection": G.number_of_edges() == total_edges,
    "All zones assigned to a component": assigned_zones == total_vertices,
    "Expected four components": len(components) == 4,
    "Three isolated zones identified": len(isolated_zones) == 3,
    "500 routes selected for display": len(top_edges) == 500
}

for description, passed in checks.items():
    print(f"{description}: {'PASS' if passed else 'FAIL'}")

if all(checks.values()):
    print("\nOVERALL RESULT: PASS")
else:
    print("\nOVERALL RESULT: FAIL")

spark.stop()

print("\n============================================")
print("CONNECTED COMPONENTS VISUALIZATION COMPLETE")
print("============================================")
