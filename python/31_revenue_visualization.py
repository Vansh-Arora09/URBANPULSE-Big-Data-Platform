
import os
import math

from pyspark.sql import SparkSession
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# URBANPULSE
# PHASE 5: REVENUE ANALYTICS VISUALIZATION
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 5: REVENUE ANALYTICS VISUALIZATION")
print("==========================================\n")


# ------------------------------------------------------------
# 1. SPARK SESSION
# ------------------------------------------------------------

spark = (
    SparkSession.builder
    .appName("UrbanPulse-Revenue-Visualization")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ------------------------------------------------------------
# 2. INPUT AND OUTPUT PATHS
# ------------------------------------------------------------

base_path = "results/analytics/revenue"

output_dir = "results/visualizations"

output_file = os.path.join(
    output_dir,
    "urbanpulse_revenue_analytics.html"
)

os.makedirs(output_dir, exist_ok=True)


# ------------------------------------------------------------
# 3. LOAD EXISTING ANALYTICS DATASETS
# ------------------------------------------------------------

print("1. LOADING REVENUE ANALYTICS DATASETS")

overall_df = spark.read.parquet(
    f"{base_path}/overall_revenue"
)

borough_df = spark.read.parquet(
    f"{base_path}/borough_revenue"
)

zone_df = spark.read.parquet(
    f"{base_path}/zone_revenue"
)

hourly_df = spark.read.parquet(
    f"{base_path}/hourly_revenue"
)

# Aggregated datasets are small enough for Pandas.

overall = overall_df.toPandas()
borough = borough_df.toPandas()
zone = zone_df.toPandas()
hourly = hourly_df.toPandas()

print("Overall records:", len(overall))
print("Borough records:", len(borough))
print("Zone records:", len(zone))
print("Hourly records:", len(hourly))


# ------------------------------------------------------------
# 4. VALIDATE INPUT DATA
# ------------------------------------------------------------

print("\n2. VALIDATING INPUT DATA")

required_columns = {
    "overall": [
        "total_trips",
        "total_fare_revenue",
        "total_trip_amount",
        "average_fare",
        "average_trip_amount",
        "total_tip_amount",
        "average_tip"
    ],

    "borough": [
        "pickup_borough",
        "total_trips",
        "total_fare_revenue",
        "total_trip_amount",
        "revenue_share_percent"
    ],

    "zone": [
        "pickup_zone",
        "pickup_borough",
        "total_trips",
        "total_fare_revenue",
        "total_trip_amount",
        "average_trip_amount"
    ],

    "hourly": [
        "pickup_hour",
        "total_trips",
        "total_fare_revenue",
        "total_trip_amount",
        "average_trip_amount",
        "average_tip"
    ]
}

datasets = {
    "overall": overall,
    "borough": borough,
    "zone": zone,
    "hourly": hourly
}

column_checks = []

for name, required in required_columns.items():

    missing = [
        col for col in required
        if col not in datasets[name].columns
    ]

    passed = len(missing) == 0

    column_checks.append(passed)

    print(
        f"{name.upper()} required columns:",
        "PASS" if passed else f"FAIL - Missing {missing}"
    )


count_checks = {
    "Overall summary": len(overall) == 1,
    "Borough records": len(borough) > 0,
    "Zone records": len(zone) > 0,
    "Hourly records": len(hourly) == 24
}

for name, passed in count_checks.items():

    print(
        name + ":",
        "PASS" if passed else "FAIL"
    )


if not all(column_checks):
    raise ValueError("Required dataset columns are missing.")

if not all(count_checks.values()):
    raise ValueError("One or more dataset record-count checks failed.")


# ------------------------------------------------------------
# 5. EXTRACT OVERALL FINANCIAL METRICS
# ------------------------------------------------------------

print("\n3. EXTRACTING OVERALL FINANCIAL METRICS")

if len(overall) != 1:
    raise ValueError(
        "Overall revenue dataset must contain exactly one record."
    )

summary = overall.iloc[0]

total_trips = int(summary["total_trips"])

total_fare = float(
    summary["total_fare_revenue"]
)

total_amount = float(
    summary["total_trip_amount"]
)

average_fare = float(
    summary["average_fare"]
)

average_amount = float(
    summary["average_trip_amount"]
)

total_tips = float(
    summary["total_tip_amount"]
)

average_tip = float(
    summary["average_tip"]
)

print(f"Eligible trips: {total_trips:,}")
print(f"Fare revenue: ${total_fare:,.2f}")
print(f"Total trip amount: ${total_amount:,.2f}")
print(f"Average fare: ${average_fare:.2f}")
print(f"Average trip amount: ${average_amount:.2f}")
print(f"Total tips: ${total_tips:,.2f}")
print(f"Average tip: ${average_tip:.2f}")


# ------------------------------------------------------------
# 6. PREPARE DATA FOR VISUALIZATION
# ------------------------------------------------------------

borough = borough.sort_values(
    "total_fare_revenue",
    ascending=False
)

hourly = hourly.sort_values(
    "pickup_hour"
)

top_zones_amount = zone.nlargest(
    10,
    "total_trip_amount"
).sort_values(
    "total_trip_amount",
    ascending=True
)

top_zones_fare = zone.nlargest(
    10,
    "total_fare_revenue"
).sort_values(
    "total_fare_revenue",
    ascending=True
)

top_zones_average = zone.nlargest(
    10,
    "average_trip_amount"
).sort_values(
    "average_trip_amount",
    ascending=True
)

top_zones_trips = zone.nlargest(
    10,
    "total_trips"
).sort_values(
    "total_trips",
    ascending=True
)


# ------------------------------------------------------------
# 7. REVENUE RECONCILIATION
# ------------------------------------------------------------

print("\n4. REVENUE RECONCILIATION")


def close_enough(a, b, tolerance=0.01):

    return math.isclose(
        float(a),
        float(b),
        rel_tol=1e-8,
        abs_tol=tolerance
    )


borough_fare = borough["total_fare_revenue"].sum()

hourly_fare = hourly["total_fare_revenue"].sum()

zone_fare = zone["total_fare_revenue"].sum()

borough_trips = borough["total_trips"].sum()

hourly_trips = hourly["total_trips"].sum()


reconciliation_checks = {
    "Borough fare revenue matches overall":
        close_enough(borough_fare, total_fare),

    "Hourly fare revenue matches overall":
        close_enough(hourly_fare, total_fare),

    "Borough trip count matches overall":
        borough_trips == total_trips,

    "Hourly trip count matches overall":
        hourly_trips == total_trips,

    "Hourly dataset contains all 24 hours":
        sorted(hourly["pickup_hour"].tolist()) == list(range(24))
}


for name, passed in reconciliation_checks.items():

    print(
        name + ":",
        "PASS" if passed else "FAIL"
    )


print(f"\nBorough fare revenue: ${borough_fare:,.2f}")

print(f"Hourly fare revenue: ${hourly_fare:,.2f}")

print(f"Zone fare revenue: ${zone_fare:,.2f}")

print(
    "Note: These are existing aggregated analytics outputs. "
    "No raw-data aggregation is performed here."
)


if not all(reconciliation_checks.values()):
    raise ValueError("Revenue reconciliation failed.")


# ------------------------------------------------------------
# 8. CREATE DASHBOARD LAYOUT
# ------------------------------------------------------------

print("\n5. BUILDING INTERACTIVE REVENUE DASHBOARD")

fig = make_subplots(

    rows=4,

    cols=2,

    subplot_titles=(

        "Borough-wise Fare vs Total Trip Revenue",

        "Borough Revenue Contribution",

        "Hourly Revenue Performance",

        "Average Trip Amount and Tip by Hour",

        "Top 10 Zones by Total Trip Amount",

        "Top 10 Zones by Average Trip Amount",

        "Top 10 Zones by Fare Revenue",

        "Top 10 Zones by Trip Volume"
    ),

    specs=[
        [{}, {"type": "domain"}],
        [{}, {}],
        [{}, {}],
        [{}, {}]
    ],

    vertical_spacing=0.14,

    horizontal_spacing=0.19
)


# ------------------------------------------------------------
# CHART 1: BOROUGH REVENUE COMPARISON
# ------------------------------------------------------------

fig.add_trace(

    go.Bar(

        x=borough["pickup_borough"],

        y=borough["total_fare_revenue"],

        name="Fare Revenue",

        hovertemplate=(
            "%{x}<br>"
            "Fare Revenue: $%{y:,.2f}"
            "<extra></extra>"
        )
    ),

    row=1,

    col=1
)


fig.add_trace(

    go.Bar(

        x=borough["pickup_borough"],

        y=borough["total_trip_amount"],

        name="Total Trip Amount",

        hovertemplate=(
            "%{x}<br>"
            "Total Trip Amount: $%{y:,.2f}"
            "<extra></extra>"
        )
    ),

    row=1,

    col=1
)


# ------------------------------------------------------------
# CHART 2: BOROUGH REVENUE SHARE
# ------------------------------------------------------------

fig.add_trace(

    go.Pie(

        labels=borough["pickup_borough"],

        values=borough["revenue_share_percent"],

        hole=0.48,

        name="Revenue Share",

        textinfo="label+percent",

        hovertemplate=(
            "%{label}<br>"
            "Revenue Share: %{value:.2f}%"
            "<extra></extra>"
        )
    ),

    row=1,

    col=2
)


# ------------------------------------------------------------
# CHART 3: HOURLY REVENUE PERFORMANCE
# ------------------------------------------------------------

fig.add_trace(

    go.Scatter(

        x=hourly["pickup_hour"],

        y=hourly["total_fare_revenue"],

        mode="lines+markers",

        name="Hourly Fare Revenue",

        line=dict(width=3),

        hovertemplate=(
            "Hour: %{x}:00<br>"
            "Fare Revenue: $%{y:,.2f}"
            "<extra></extra>"
        )
    ),

    row=2,

    col=1
)


fig.add_trace(

    go.Scatter(

        x=hourly["pickup_hour"],

        y=hourly["total_trip_amount"],

        mode="lines+markers",

        name="Hourly Total Trip Amount",

        line=dict(width=3),

        hovertemplate=(
            "Hour: %{x}:00<br>"
            "Total Trip Amount: $%{y:,.2f}"
            "<extra></extra>"
        )
    ),

    row=2,

    col=1
)


# ------------------------------------------------------------
# CHART 4: HOURLY AVERAGE TRIP AMOUNT AND TIP
# ------------------------------------------------------------

fig.add_trace(

    go.Scatter(

        x=hourly["pickup_hour"],

        y=hourly["average_trip_amount"],

        mode="lines+markers",

        name="Average Trip Amount",

        hovertemplate=(
            "Hour: %{x}:00<br>"
            "Average Trip Amount: $%{y:.2f}"
            "<extra></extra>"
        )
    ),

    row=2,

    col=2
)


fig.add_trace(

    go.Scatter(

        x=hourly["pickup_hour"],

        y=hourly["average_tip"],

        mode="lines+markers",

        name="Average Tip",

        hovertemplate=(
            "Hour: %{x}:00<br>"
            "Average Tip: $%{y:.2f}"
            "<extra></extra>"
        )
    ),

    row=2,

    col=2
)


# ------------------------------------------------------------
# CHART 5: TOP ZONES BY TOTAL TRIP AMOUNT
# ------------------------------------------------------------

fig.add_trace(

    go.Bar(

        x=top_zones_amount["total_trip_amount"],

        y=top_zones_amount["pickup_zone"],

        orientation="h",

        name="Zone Total Amount",

        hovertemplate=(
            "%{y}<br>"
            "Total Amount: $%{x:,.2f}"
            "<extra></extra>"
        )
    ),

    row=3,

    col=1
)


# ------------------------------------------------------------
# CHART 6: TOP ZONES BY AVERAGE TRIP AMOUNT
# ------------------------------------------------------------

fig.add_trace(

    go.Bar(

        x=top_zones_average["average_trip_amount"],

        y=top_zones_average["pickup_zone"],

        orientation="h",

        name="Average Trip Amount",

        hovertemplate=(
            "%{y}<br>"
            "Average Amount: $%{x:.2f}"
            "<extra></extra>"
        )
    ),

    row=3,

    col=2
)


# ------------------------------------------------------------
# CHART 7: TOP ZONES BY FARE REVENUE
# ------------------------------------------------------------

fig.add_trace(

    go.Bar(

        x=top_zones_fare["total_fare_revenue"],

        y=top_zones_fare["pickup_zone"],

        orientation="h",

        name="Zone Fare Revenue",

        hovertemplate=(
            "%{y}<br>"
            "Fare Revenue: $%{x:,.2f}"
            "<extra></extra>"
        )
    ),

    row=4,

    col=1
)


# ------------------------------------------------------------
# CHART 8: TOP ZONES BY TRIP VOLUME
# ------------------------------------------------------------

fig.add_trace(

    go.Bar(

        x=top_zones_trips["total_trips"],

        y=top_zones_trips["pickup_zone"],

        orientation="h",

        name="Zone Trip Volume",

        hovertemplate=(
            "%{y}<br>"
            "Trips: %{x:,}"
            "<extra></extra>"
        )
    ),

    row=4,

    col=2
)


# ------------------------------------------------------------
# 9. AXIS FORMATTING
# ------------------------------------------------------------

fig.update_xaxes(

    title_text="Borough",

    tickangle=-25,

    tickfont=dict(size=10),

    automargin=True,

    row=1,

    col=1
)


fig.update_yaxes(

    title_text="Revenue (USD)",

    tickprefix="$",

    tickformat="~s",

    automargin=True,

    row=1,

    col=1
)


# Hourly charts

for col in [1, 2]:

    fig.update_xaxes(

        title_text="Pickup Hour",

        tickmode="linear",

        dtick=2,

        tickfont=dict(size=10),

        automargin=True,

        row=2,

        col=col
    )


fig.update_yaxes(

    title_text="Revenue (USD)",

    tickprefix="$",

    tickformat="~s",

    automargin=True,

    row=2,

    col=1
)


fig.update_yaxes(

    title_text="Amount (USD)",

    tickprefix="$",

    automargin=True,

    row=2,

    col=2
)


# Format horizontal bar chart axes

for row, col in [

    (3, 1),

    (3, 2),

    (4, 1)
]:

    fig.update_xaxes(

        tickprefix="$",

        tickformat="~s",

        automargin=True,

        tickfont=dict(size=10),

        row=row,

        col=col
    )


fig.update_xaxes(

    title_text="Number of Trips",

    tickformat=",",

    automargin=True,

    row=4,

    col=2
)


# Long taxi-zone names need extra room.

for row, col in [

    (3, 1),

    (3, 2),

    (4, 1),

    (4, 2)
]:

    fig.update_yaxes(

        automargin=True,

        tickfont=dict(size=10),

        row=row,

        col=col
    )


# ------------------------------------------------------------
# 10. DASHBOARD TITLE AND LAYOUT
# ------------------------------------------------------------

fig.update_layout(

    title=dict(

        text=(
            "<b>URBANPULSE | REVENUE ANALYTICS DASHBOARD</b>"
            "<br><sup>NYC Yellow Taxi | September 2026</sup>"
        ),

        x=0.5,

        xanchor="center",

        y=0.985,

        yanchor="top",

        font=dict(size=23)
    ),

    template="plotly_white",

    width=1600,

    height=2300,

    barmode="group",

    hovermode="closest",

    legend=dict(

        orientation="h",

        yanchor="bottom",

        y=1.025,

        xanchor="center",

        x=0.5,

        font=dict(size=11)
    ),

    margin=dict(

        t=340,

        b=110,

        l=180,

        r=150
    ),

    font=dict(

        family="Arial",

        size=12
    )
)



# ------------------------------------------------------------
# 11. KPI CARDS
# ------------------------------------------------------------

kpis = [

    ("ELIGIBLE TRIPS", f"{total_trips:,}"),

    ("FARE REVENUE", f"${total_fare / 1_000_000:.2f}M"),

    ("TOTAL TRIP AMOUNT", f"${total_amount / 1_000_000:.2f}M"),

    ("AVERAGE FARE", f"${average_fare:.2f}"),

    ("AVERAGE TRIP AMOUNT", f"${average_amount:.2f}"),

    ("TOTAL TIPS", f"${total_tips / 1_000_000:.2f}M")
]


for i, (label, value) in enumerate(kpis):

    x_position = 0.083 + i * 0.167

    # KPI card background
    fig.add_shape(

        type="rect",

        x0=x_position - 0.072,

        x1=x_position + 0.072,

        y0=1.055,

        y1=1.145,

        xref="paper",

        yref="paper",

        line=dict(
            color="#D9E2EC",
            width=1
        ),

        fillcolor="#F5F8FC",

        layer="below"
    )

    # KPI label - separate annotation
    fig.add_annotation(

        x=x_position,

        y=1.122,

        xref="paper",

        yref="paper",

        text=f"<b>{label}</b>",

        showarrow=False,

        xanchor="center",

        yanchor="middle",

        font=dict(
            size=10,
            color="#526477"
        )
    )

    # KPI value - separate annotation
    fig.add_annotation(

        x=x_position,

        y=1.082,

        xref="paper",

        yref="paper",

        text=f"<b>{value}</b>",

        showarrow=False,

        xanchor="center",

        yanchor="middle",

        font=dict(
            size=16,
            color="#172B4D"
        )
    )


# ------------------------------------------------------------
# 12. IMPROVE SUBPLOT TITLE READABILITY
# ------------------------------------------------------------

for annotation in fig.layout.annotations:

    # Keep KPI annotation styling separate.
    if annotation.text and "<br><span" in annotation.text:
        continue

    annotation.font = dict(

        size=13,

        family="Arial",

        color="#263445"
    )


# ------------------------------------------------------------
# 13. SAVE INTERACTIVE HTML DASHBOARD
# ------------------------------------------------------------

print("\n6. SAVING INTERACTIVE DASHBOARD")

fig.write_html(

    output_file,

    include_plotlyjs=True,

    full_html=True,

    config={

        "responsive": True,

        "displaylogo": False
    }
)


file_size_mb = os.path.getsize(output_file) / (
    1024 * 1024
)


# ------------------------------------------------------------
# 14. VISUALIZATION SUMMARY
# ------------------------------------------------------------

print("\n==========================================")

print("REVENUE VISUALIZATION SUMMARY")

print("==========================================")

print("Total boroughs:", len(borough))

print("Total zones:", len(zone))

print("Hourly observations:", len(hourly))

print("Chart panels: 8")

print("Plotly traces:", len(fig.data))

print(f"Dashboard size: {file_size_mb:.2f} MB")

print("Output:", output_file)


# ------------------------------------------------------------
# 15. FINAL VALIDATION
# ------------------------------------------------------------

print("\n7. FINAL VALIDATION")

final_checks = {

    "All input datasets loaded":

        all(len(df) > 0 for df in datasets.values()),


    "All required columns available":

        all(column_checks),


    "Exactly 24 hourly observations":

        len(hourly) == 24,


    "Eight borough records available":

        len(borough) == 8,


    "Zone records available":

        len(zone) > 0,


    "Eleven dashboard traces created":

        len(fig.data) == 11,


    "HTML dashboard created":

        os.path.exists(output_file),


    "Dashboard file is non-empty":

        os.path.exists(output_file)
        and os.path.getsize(output_file) > 0
}


passed = 0

for name, result in final_checks.items():

    print(

        f"{name}:",

        "PASS" if result else "FAIL"
    )

    if result:

        passed += 1


print("\n==========================================")

print(
    f"FINAL RESULT: {passed}/{len(final_checks)} CHECKS PASSED"
)

print("==========================================")


spark.stop()

print("\nURBANPULSE REVENUE VISUALIZATION COMPLETED.")
