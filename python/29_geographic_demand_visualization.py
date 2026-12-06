
from pyspark.sql import SparkSession
import geopandas as gpd
import pandas as pd
import folium
import branca.colormap as cm
import os

# ==========================================
# URBANPULSE
# PHASE 5: GEOGRAPHIC DEMAND VISUALIZATION
# ==========================================

print("\n========== URBANPULSE ==========")
print("PHASE 5: GEOGRAPHIC DEMAND VISUALIZATION")
print("==========================================")

# 1. INITIALIZE SPARK

spark = (
    SparkSession.builder
    .appName("UrbanPulseGeographicDemandVisualization")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. LOAD ZONE-WISE PICKUP DEMAND

print("\n1. LOADING PICKUP DEMAND DATA")

demand_path = "results/analytics/spatial_demand/zone_wise_demand.parquet"

demand_spark = spark.read.parquet(demand_path)

demand_rows = demand_spark.collect()

demand_df = pd.DataFrame(
    [row.asDict() for row in demand_rows]
)

print("Demand records:", len(demand_df))
print("Demand columns:", list(demand_df.columns))

# 3. LOAD TAXI ZONE SHAPEFILE

print("\n2. LOADING TAXI ZONE BOUNDARIES")

shapefile_path = (
    "dataset/raw/taxi_zones/taxi_zones/taxi_zones.shp"
)

zones = gpd.read_file(shapefile_path)

print("Boundary polygons:", len(zones))
print("Original CRS:", zones.crs)

# 4. REPROJECT TO LATITUDE AND LONGITUDE

zones = zones.to_crs(epsg=4326)

print("Reprojected CRS:", zones.crs)

# 5. VALIDATE JOIN KEYS

print("\n3. VALIDATING JOIN KEYS")

if demand_df["PULocationID"].isna().any():
    raise ValueError("Null PULocationID values found")

if zones["LocationID"].isna().any():
    raise ValueError("Null LocationID values found")

if demand_df["PULocationID"].duplicated().any():
    raise ValueError("Duplicate demand LocationIDs found")

if zones["LocationID"].duplicated().any():
    raise ValueError("Duplicate boundary LocationIDs found")

demand_df["PULocationID"] = demand_df["PULocationID"].astype(int)
zones["LocationID"] = zones["LocationID"].astype(int)

print("Demand IDs unique: PASS")
print("Boundary IDs unique: PASS")

# 6. JOIN DEMAND WITH GEOGRAPHIC BOUNDARIES

print("\n4. JOINING DEMAND WITH TAXI ZONES")

merged = zones.merge(
    demand_df,
    left_on="LocationID",
    right_on="PULocationID",
    how="left",
    indicator=True
)

matched = int((merged["_merge"] == "both").sum())
unmatched_boundaries = int((merged["_merge"] == "left_only").sum())

demand_without_polygon = sorted(
    set(demand_df["PULocationID"])
    - set(zones["LocationID"])
)

print("Total boundary polygons:", len(zones))
print("Matched polygons:", matched)
print("Polygons without demand records:", unmatched_boundaries)
print("Demand IDs without polygons:", demand_without_polygon)

# Preserve the distinction between missing demand and zero demand.
merged["demand_available"] = merged["_merge"] == "both"

merged["total_pickups_map"] = (
    merged["total_pickups"]
    .fillna(0)
    .astype(int)
)

merged["demand_status"] = merged["demand_available"].map(
    {True: "Demand data available", False: "No matching demand record"}
)

# 7. CREATE COLOUR SCALE

print("\n5. CREATING DEMAND COLOUR SCALE")

maximum_demand = int(merged["total_pickups_map"].max())

if maximum_demand <= 0:
    raise ValueError("No positive pickup demand found")

color_scale = cm.linear.YlOrRd_09.scale(
    0,
    maximum_demand
)

color_scale.caption = "Total September 2026 pickups per taxi zone"

# 8. CREATE FOLIUM MAP

print("\n6. GENERATING INTERACTIVE MAP")

m = folium.Map(
    location=[40.7128, -74.0060],
    zoom_start=10,
    tiles=None
)
def style_function(feature):

    properties = feature["properties"]

    if not properties["demand_available"]:
        fill = "#9CA3AF"
    else:
        fill = color_scale(properties["total_pickups_map"])

    return {
        "fillColor": fill,
        "color": "#374151",
        "weight": 0.5,
        "fillOpacity": 0.75
    }

tooltip = folium.GeoJsonTooltip(
    fields=[
        "LocationID",
        "zone",
        "borough",
        "total_pickups",
        "demand_share_percent",
        "average_pickups_per_day",
        "demand_rank",
        "demand_status"
    ],
    aliases=[
        "Taxi Zone ID:",
        "Zone:",
        "Borough:",
        "Total Pickups:",
        "Demand Share (%):",
        "Average Pickups/Day:",
        "Demand Rank:",
        "Data Status:"
    ],
    localize=True,
    sticky=False,
    labels=True
)

folium.GeoJson(
    merged,
    name="Taxi Zone Pickup Demand",
    style_function=style_function,
    tooltip=tooltip
).add_to(m)

color_scale.add_to(m)

folium.LayerControl().add_to(m)

# 9. ADD MAP TITLE

title_html = """
<div style="
position: fixed;
top: 10px;
left: 50%;
transform: translateX(-50%);
z-index: 9999;
background-color: white;
padding: 10px 18px;
border-radius: 6px;
border: 1px solid #999;
font-size: 17px;
font-weight: bold;
">
URBANPULSE | NYC TAXI PICKUP DEMAND | SEPTEMBER 2026
</div>
"""

m.get_root().html.add_child(
    folium.Element(title_html)
)

# 10. SAVE VISUALIZATION

output_dir = "results/visualizations"
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(
    output_dir,
    "urbanpulse_geographic_demand.html"
)

m.save(output_file)

print("\n7. MAP SAVED")
print("File:", output_file)

# 11. VALIDATION

print("\n8. FINAL VALIDATION")

checks = {
    "All boundary polygons retained": len(merged) == len(zones),
    "All demand records represented in join": (
        matched + len(demand_without_polygon) == len(demand_df)
    ),
    "All geometries valid": merged.geometry.is_valid.all(),
    "All geometries have coordinates": (
        merged.geometry.notna().all()
    ),
    "Map file created": os.path.exists(output_file),
    "Map file is non-empty": (
        os.path.exists(output_file)
        and os.path.getsize(output_file) > 0
    )
}

for description, passed in checks.items():
    print(f"{description}: {'PASS' if passed else 'FAIL'}")

if all(checks.values()):
    print("\nOVERALL RESULT: PASS")
else:
    print("\nOVERALL RESULT: FAIL")

print("\nMAP FILE SIZE:", round(os.path.getsize(output_file) / 1024, 2), "KB")

spark.stop()

print("\n==========================================")
print("GEOGRAPHIC DEMAND VISUALIZATION COMPLETE")
print("==========================================")
