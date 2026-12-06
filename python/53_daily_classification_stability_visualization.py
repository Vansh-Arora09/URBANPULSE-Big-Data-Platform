
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pyspark.sql import SparkSession


# ============================================================
# URBANPULSE
# PHASE 8: DAILY CLASSIFICATION MODEL STABILITY
# ============================================================

BASE_PATH = (
    "results/machine_learning/classification/"
    "final_classification_leaderboard/daily"
)

OUTPUT_PATH = (
    "results/visualizations/"
    "urbanpulse_daily_classification_stability.html"
)

os.makedirs("results/visualizations", exist_ok=True)

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Daily_Classification_Stability")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\n========== URBANPULSE ==========")
print("PHASE 8: DAILY CLASSIFICATION MODEL STABILITY")
print("==============================================\n")


# ------------------------------------------------------------
# 1. LOAD DAILY METRICS
# ------------------------------------------------------------

print("1. LOADING DAILY CLASSIFICATION METRICS")

df = spark.read.parquet(BASE_PATH)

print("Total records:", df.count())

pdf = df.toPandas()

pdf["pickup_date"] = pd.to_datetime(pdf["pickup_date"])

pdf = pdf.sort_values(
    ["pickup_date", "model"]
).reset_index(drop=True)

models = sorted(pdf["model"].unique())
dates = sorted(pdf["pickup_date"].unique())

print("Models:", len(models))
print("Testing days:", len(dates))
print("Total predictions per day per model:",
      pdf["total_predictions"].unique())


# ------------------------------------------------------------
# 2. PREPARE VISUALIZATION DATA
# ------------------------------------------------------------

print("\n2. PREPARING DAILY PERFORMANCE DATA")

metrics = [
    ("accuracy", "Accuracy"),
    ("weighted_f1", "Weighted F1"),
    ("macro_f1", "Macro F1")
]

for column, metric_name in metrics:

    best_rows = (
        pdf.loc[pdf.groupby("pickup_date")[column].idxmax()]
        [["pickup_date", "model", column]]
        .sort_values("pickup_date")
    )

    print(f"\nBest model by daily {metric_name}:")

    for _, row in best_rows.iterrows():
        print(
            f"{row['pickup_date'].strftime('%Y-%m-%d')}: "
            f"{row['model']} ({row[column]:.4f})"
        )


# ------------------------------------------------------------
# 3. CREATE DAILY METRIC COMPARISON
# ------------------------------------------------------------

print("\n3. GENERATING DAILY METRIC COMPARISON")

fig = make_subplots(
    rows=3,
    cols=1,
    subplot_titles=(
        "Daily Classification Accuracy",
        "Daily Weighted F1-Score",
        "Daily Macro F1-Score"
    ),
    vertical_spacing=0.12
)

metric_columns = [
    ("accuracy", 1),
    ("weighted_f1", 2),
    ("macro_f1", 3)
]

for metric, row_number in metric_columns:

    for model in models:

        model_df = pdf[pdf["model"] == model]

        fig.add_trace(
            go.Scatter(
                x=model_df["pickup_date"],
                y=model_df[metric],
                mode="lines+markers",
                name=model,
                legendgroup=model,
                showlegend=(row_number == 1),
                hovertemplate=(
                    "Date: %{x|%Y-%m-%d}<br>"
                    "Score: %{y:.4f}<extra>"
                    + model
                    + "</extra>"
                )
            ),
            row=row_number,
            col=1
        )

    fig.update_yaxes(
        title_text="Score",
        range=[0, 1],
        row=row_number,
        col=1
    )

    fig.update_xaxes(
        title_text="Testing Date",
        tickformat="%d %b",
        row=row_number,
        col=1
    )

fig.update_layout(
    title={
        "text": (
            "URBANPULSE | Daily Classification Model Stability"
        ),
        "x": 0.5,
        "xanchor": "center"
    },
    height=1050,
    template="plotly_white",
    hovermode="x unified",
    legend_title="Classification Models"
)


# ------------------------------------------------------------
# 4. CREATE DAILY ACCURACY HEATMAP
# ------------------------------------------------------------

print("\n4. GENERATING DAILY ACCURACY HEATMAP")

accuracy_pivot = pdf.pivot(
    index="model",
    columns="pickup_date",
    values="accuracy"
)

heatmap = go.Figure(
    data=go.Heatmap(
        z=accuracy_pivot.values,
        x=[
            date.strftime("%Y-%m-%d")
            for date in accuracy_pivot.columns
        ],
        y=accuracy_pivot.index.tolist(),
        zmin=0,
        zmax=1,
        colorscale="Viridis",
        text=accuracy_pivot.values,
        texttemplate="%{text:.3f}",
        colorbar=dict(title="Accuracy")
    )
)

heatmap.update_layout(
    title="Daily Classification Accuracy Heatmap",
    template="plotly_white",
    height=450,
    xaxis_title="Testing Date",
    yaxis_title="Model"
)


# ------------------------------------------------------------
# 5. CREATE MODEL STABILITY SUMMARY
# ------------------------------------------------------------

print("\n5. CALCULATING MODEL STABILITY SUMMARY")

stability = (
    pdf.groupby("model")
    .agg(
        average_accuracy=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        average_weighted_f1=("weighted_f1", "mean"),
        weighted_f1_std=("weighted_f1", "std"),
        average_macro_f1=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std")
    )
    .reset_index()
)

stability = stability.sort_values(
    "average_accuracy",
    ascending=False
)

print("\nMODEL STABILITY SUMMARY")

for _, row in stability.iterrows():

    print(f"\n{row['model']}")

    print(
        f"Average Accuracy: {row['average_accuracy']:.4f}"
    )

    print(
        f"Accuracy Std Dev: {row['accuracy_std']:.4f}"
    )

    print(
        f"Average Weighted F1: "
        f"{row['average_weighted_f1']:.4f}"
    )

    print(
        f"Average Macro F1: "
        f"{row['average_macro_f1']:.4f}"
    )


# ------------------------------------------------------------
# 6. CREATE STABILITY VISUALIZATION
# ------------------------------------------------------------

print("\n6. GENERATING MODEL STABILITY VISUALIZATION")

stability_fig = go.Figure()

stability_fig.add_trace(
    go.Bar(
        x=stability["model"],
        y=stability["average_accuracy"],
        name="Average Accuracy"
    )
)

stability_fig.update_layout(
    title="Average Classification Accuracy Across Testing Days",
    template="plotly_white",
    height=500,
    yaxis=dict(
        title="Average Accuracy",
        range=[0, 1]
    ),
    xaxis_title="Classification Model"
)


# ------------------------------------------------------------
# 7. SAVE DASHBOARD
# ------------------------------------------------------------

print("\n7. SAVING DAILY STABILITY DASHBOARD")

fig.write_html(
    OUTPUT_PATH,
    include_plotlyjs=True
)

print("Dashboard saved:", OUTPUT_PATH)

print("\n========== FINAL SUMMARY ==========")
print("Classification models:", len(models))
print("Testing days:", len(dates))
print("Daily metric records:", len(pdf))
print(
    "Best average accuracy model:",
    stability.iloc[0]["model"]
)
print(
    "Best average accuracy:",
    f"{stability.iloc[0]['average_accuracy']:.4f}"
)

print("\nPHASE 8 DAILY CLASSIFICATION VISUALIZATION COMPLETED.")
print("==============================================")

spark.stop()
