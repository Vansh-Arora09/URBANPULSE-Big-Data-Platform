
"""
URBANPULSE
PHASE 5: TEMPORAL DEMAND VISUALIZATION

Creates an interactive six-chart dashboard using
the temporal analytics generated in Phase 4.
"""

import os
import sys

from pyspark.sql import SparkSession

import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_DIR = os.path.join(
    BASE_DIR, "results", "analytics", "temporal_demand"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "results", "visualizations"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "urbanpulse_temporal_demand.html"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def banner(message):
    print("\n" + "=" * 55)
    print(message)
    print("=" * 55)


banner("URBANPULSE")
print("PHASE 5: TEMPORAL DEMAND VISUALIZATION")


# ============================================================
# 2. INITIALIZE SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("UrbanPulseTemporalDemandVisualization")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


try:

    # ========================================================
    # 3. LOAD TEMPORAL ANALYTICS DATASETS
    # ========================================================

    banner("1. LOADING TEMPORAL ANALYTICS DATA")

    dataset_paths = {
        "daily": "daily_demand.parquet",
        "hourly": "hourly_demand.parquet",
        "peak": "peak_nonpeak_demand.parquet",
        "period": "time_period_demand.parquet",
        "weekday": "weekday_demand.parquet",
        "weekend": "weekday_weekend_comparison.parquet"
    }

    data = {}

    for name, filename in dataset_paths.items():

        path = os.path.join(INPUT_DIR, filename)

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        spark_df = spark.read.parquet(path)

        data[name] = spark_df.toPandas()

        print(
            f"{name.title():<12}: "
            f"{len(data[name])} records loaded"
        )

    daily_df = data["daily"]
    hourly_df = data["hourly"]
    peak_df = data["peak"]
    period_df = data["period"]
    weekday_df = data["weekday"]
    weekend_df = data["weekend"]


    # ========================================================
    # 4. DATA VALIDATION
    # ========================================================

    banner("2. VALIDATING DATA")

    expected_counts = {
        "daily": 30,
        "hourly": 24,
        "peak": 2,
        "period": 5,
        "weekday": 7,
        "weekend": 2
    }

    validation_results = []

    for name, expected in expected_counts.items():

        actual = len(data[name])

        passed = actual == expected

        validation_results.append(passed)

        print(
            f"{name.title()} record count "
            f"({actual}/{expected}): "
            f"{'PASS' if passed else 'FAIL'}"
        )

    # Verify that all aggregate datasets describe
    # the same September pickup population.

    aggregate_totals = {
        name: int(data[name]["total_pickups"].sum())
        for name in [
            "daily", "hourly", "peak",
            "period", "weekday", "weekend"
        ]
    }

    print("\nAggregate pickup totals:")

    for name, total in aggregate_totals.items():
        print(f"{name.title():<12}: {total:,}")

    totals_consistent = (
        len(set(aggregate_totals.values())) == 1
    )

    validation_results.append(totals_consistent)

    print(
        "\nAggregate totals consistent:",
        "PASS" if totals_consistent else "FAIL"
    )

    if not all(validation_results):
        raise ValueError(
            "Data validation failed. "
            "Please inspect the source datasets."
        )


    # ========================================================
    # 5. PREPARE DATA FOR VISUALIZATION
    # ========================================================

    banner("3. PREPARING VISUALIZATION DATA")

    daily_df = daily_df.sort_values("pickup_date")

    hourly_df = hourly_df.sort_values("pickup_hour")

    weekday_df = weekday_df.sort_values("day_of_week")

    period_order = [
        "Overnight",
        "Morning",
        "Midday",
        "Evening",
        "Night"
    ]

    period_df["pickup_time_period"] = (
        period_df["pickup_time_period"]
        .astype(str)
    )

    period_df["pickup_time_period"] = (
        __import__("pandas").Categorical(
            period_df["pickup_time_period"],
            categories=period_order,
            ordered=True
        )
    )

    period_df = period_df.sort_values(
        "pickup_time_period"
    )

    hourly_labels = [
        f"{hour:02d}:00"
        for hour in hourly_df["pickup_hour"]
    ]

    print("Daily, hourly, weekday and period data sorted.")
    print("Chart datasets prepared successfully.")


    # ========================================================
    # 6. CREATE DASHBOARD LAYOUT
    # ========================================================

    banner("4. BUILDING INTERACTIVE DASHBOARD")

    fig = make_subplots(
        rows=3,
        cols=2,

        subplot_titles=(
            "Daily Pickup Demand — September 2026",
            "Hourly Pickup Demand — 24-Hour Profile",
            "Average Daily Demand by Weekday",
            "Weekday vs Weekend — Average Daily Pickups",
            "Demand Distribution Across Time Periods",
            "Peak vs Non-Peak — Average Hourly Demand"
        ),

        vertical_spacing=0.12,
        horizontal_spacing=0.10
    )


    # ========================================================
    # CHART 1: DAILY DEMAND TREND
    # ========================================================

    fig.add_trace(
        go.Scatter(
            x=daily_df["pickup_date"],
            y=daily_df["total_pickups"],

            mode="lines+markers",

            name="Daily Pickups",

            line=dict(
                color="#2563EB",
                width=3
            ),

            marker=dict(size=6),

            hovertemplate=(
                "Date: %{x|%d %b %Y}<br>"
                "Pickups: %{y:,.0f}"
                "<extra></extra>"
            )
        ),

        row=1,
        col=1
    )


    # ========================================================
    # CHART 2: HOURLY DEMAND
    # ========================================================

    fig.add_trace(
        go.Bar(
            x=hourly_labels,
            y=hourly_df["total_pickups"],

            name="Hourly Pickups",

            marker_color="#0EA5E9",

            hovertemplate=(
                "Hour: %{x}<br>"
                "Total Pickups: %{y:,.0f}"
                "<extra></extra>"
            )
        ),

        row=1,
        col=2
    )


    # ========================================================
    # CHART 3: WEEKDAY DEMAND
    # ========================================================

    fig.add_trace(
        go.Bar(
            x=weekday_df["day_name"],
            y=weekday_df["average_daily_pickups"],

            name="Average Daily Pickups",

            marker_color="#8B5CF6",

            hovertemplate=(
                "Day: %{x}<br>"
                "Average Daily Pickups: %{y:,.2f}"
                "<extra></extra>"
            )
        ),

        row=2,
        col=1
    )


    # ========================================================
    # CHART 4: WEEKDAY VS WEEKEND
    # ========================================================

    fig.add_trace(
        go.Bar(
            x=weekend_df["day_type"],
            y=weekend_df["average_daily_pickups"],

            name="Average Daily Demand",

            marker_color=["#64748B", "#F59E0B"],

            text=weekend_df["average_daily_pickups"],
            texttemplate="%{text:,.0f}",
            textposition="outside",

            hovertemplate=(
                "%{x}<br>"
                "Days: %{customdata[0]}<br>"
                "Total Pickups: %{customdata[1]:,.0f}<br>"
                "Average Daily Pickups: %{y:,.2f}"
                "<extra></extra>"
            ),

            customdata=weekend_df[
                ["number_of_days", "total_pickups"]
            ].values
        ),

        row=2,
        col=2
    )


    # ========================================================
    # CHART 5: TIME PERIOD DEMAND
    # ========================================================

    fig.add_trace(
        go.Bar(
            x=period_df["pickup_time_period"].astype(str),
            y=period_df["total_pickups"],

            name="Time Period Pickups",

            marker_color="#14B8A6",

            hovertemplate=(
                "Period: %{x}<br>"
                "Total Pickups: %{y:,.0f}"
                "<extra></extra>"
            )
        ),

        row=3,
        col=1
    )


    # ========================================================
    # CHART 6: PEAK VS NON-PEAK
    # ========================================================

    fig.add_trace(
        go.Bar(
            x=peak_df["period_type"],
            y=peak_df["average_pickups_per_hour"],

            name="Average Hourly Pickups",

            marker_color=["#94A3B8", "#EF4444"],

            text=peak_df["average_pickups_per_hour"],
            texttemplate="%{text:,.0f}",
            textposition="outside",

            hovertemplate=(
                "Period: %{x}<br>"
                "Hours per Day: %{customdata[0]}<br>"
                "Total Pickups: %{customdata[1]:,.0f}<br>"
                "Average Hourly Pickups: %{y:,.2f}"
                "<extra></extra>"
            ),

            customdata=peak_df[
                ["hours_per_day", "total_pickups"]
            ].values
        ),

        row=3,
        col=2
    )


    # ========================================================
    # 7. AXIS FORMATTING
    # ========================================================

    fig.update_yaxes(
        title_text="Total Pickups",
        tickformat=",",
        row=1,
        col=1
    )

    fig.update_xaxes(
        title_text="Pickup Date",
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="Total Pickups",
        tickformat=",",
        row=1,
        col=2
    )

    fig.update_xaxes(
        title_text="Hour of Day",
        tickangle=-45,
        row=1,
        col=2
    )

    fig.update_yaxes(
        title_text="Average Daily Pickups",
        tickformat=",",
        row=2,
        col=1
    )

    fig.update_yaxes(
        title_text="Average Daily Pickups",
        tickformat=",",
        row=2,
        col=2
    )

    fig.update_yaxes(
        title_text="Total Pickups",
        tickformat=",",
        row=3,
        col=1
    )

    fig.update_yaxes(
        title_text="Average Pickups per Hour",
        tickformat=",",
        row=3,
        col=2
    )


    # ========================================================
    # 8. DASHBOARD DESIGN
    # ========================================================

    fig.update_layout(

        title=dict(
            text=(
                "URBANPULSE | TEMPORAL DEMAND ANALYTICS"
                "<br><sup>NYC Yellow Taxi — September 2026</sup>"
            ),

            x=0.5,
            xanchor="center"
        ),

        height=1250,
        width=1550,

        template="plotly_white",

        showlegend=False,

        margin=dict(
            l=80,
            r=50,
            t=130,
            b=80
        ),

        font=dict(
            family="Arial",
            size=12
        ),

        hoverlabel=dict(
            bgcolor="white",
            font_size=12
        )
    )


    # ========================================================
    # 9. SAVE DASHBOARD
    # ========================================================

    banner("5. SAVING INTERACTIVE DASHBOARD")

    fig.write_html(
        OUTPUT_FILE,

        include_plotlyjs=True,

        full_html=True
    )

    print("Dashboard saved successfully.")
    print("Output:", OUTPUT_FILE)


    # ========================================================
    # 10. FINAL VALIDATION
    # ========================================================

    banner("6. FINAL VALIDATION")

    checks = {
        "Daily demand chart has 30 records":
            len(daily_df) == 30,

        "Hourly demand chart has 24 records":
            len(hourly_df) == 24,

        "Weekday demand chart has 7 records":
            len(weekday_df) == 7,

        "Weekday/weekend comparison has 2 records":
            len(weekend_df) == 2,

        "Time period chart has 5 records":
            len(period_df) == 5,

        "Peak/non-peak comparison has 2 records":
            len(peak_df) == 2,

        "Aggregate pickup totals are consistent":
            totals_consistent,

        "Dashboard file exists":
            os.path.exists(OUTPUT_FILE),

        "Dashboard file is non-empty":
            os.path.exists(OUTPUT_FILE)
            and os.path.getsize(OUTPUT_FILE) > 0
    }

    all_passed = True

    for description, passed in checks.items():

        print(
            f"{description}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

        if not passed:
            all_passed = False

    print("\nOVERALL RESULT:",
          "PASS" if all_passed else "FAIL")

    if all_passed:

        print(
            "\nDashboard size:",
            f"{os.path.getsize(OUTPUT_FILE) / 1024:.2f} KB"
        )

        print("\nTEMPORAL DEMAND VISUALIZATION COMPLETE")

    else:
        raise RuntimeError(
            "One or more final validation checks failed."
        )


finally:

    spark.stop()
