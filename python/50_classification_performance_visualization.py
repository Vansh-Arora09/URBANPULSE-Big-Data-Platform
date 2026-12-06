
import os

from pyspark.sql import SparkSession
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# URBANPULSE
# PHASE 8: CLASSIFICATION PERFORMANCE VISUALIZATION
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 8: CLASSIFICATION PERFORMANCE VISUALIZATION")
print("================================================\n")


# ------------------------------------------------------------
# 1. SPARK SESSION
# ------------------------------------------------------------

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Classification_Performance_Visualization")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ------------------------------------------------------------
# 2. PATH CONFIGURATION
# ------------------------------------------------------------

BASE_PATH = "results/machine_learning/classification"

LEADERBOARD_PATH = (
    f"{BASE_PATH}/final_classification_leaderboard/overall"
)

OUTPUT_DIR = "results/visualizations"

OUTPUT_FILE = (
    f"{OUTPUT_DIR}/urbanpulse_classification_performance.html"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# 3. LOAD CLASSIFICATION LEADERBOARD
# ------------------------------------------------------------

print("1. LOADING CLASSIFICATION RESULTS\n")

leaderboard_df = spark.read.parquet(
    LEADERBOARD_PATH
)

leaderboard = leaderboard_df.toPandas()

leaderboard = leaderboard.sort_values(
    "macro_f1",
    ascending=False
).reset_index(drop=True)

leaderboard["accuracy_pct"] = (
    leaderboard["accuracy"] * 100
)

leaderboard["weighted_f1_pct"] = (
    leaderboard["weighted_f1"] * 100
)

leaderboard["macro_f1_pct"] = (
    leaderboard["macro_f1"] * 100
)

print("Models loaded:")
print(leaderboard[
    [
        "model",
        "accuracy_pct",
        "weighted_f1_pct",
        "macro_f1_pct"
    ]
].to_string(index=False))


# ------------------------------------------------------------
# 4. IDENTIFY BEST MODEL
# ------------------------------------------------------------

best_model = leaderboard.iloc[0]

best_model_name = best_model["model"]

best_accuracy = best_model["accuracy_pct"]

best_macro_f1 = best_model["macro_f1_pct"]

print("\n2. BEST CLASSIFICATION MODEL\n")

print(f"Model: {best_model_name}")
print(f"Accuracy: {best_accuracy:.4f}%")
print(f"Macro F1: {best_macro_f1:.4f}%")


# ------------------------------------------------------------
# 5. CREATE DASHBOARD LAYOUT
# ------------------------------------------------------------

fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=(
        "Model Accuracy Comparison",
        "Weighted F1 vs Macro F1",
        "Classification Model Ranking",
        "Best Model Performance Summary"
    ),
    specs=[
        [{"type": "bar"}, {"type": "bar"}],
        [{"type": "bar"}, {"type": "indicator"}]
    ],
    vertical_spacing=0.16,
    horizontal_spacing=0.12
)


# ------------------------------------------------------------
# 6. ACCURACY COMPARISON
# ------------------------------------------------------------

fig.add_trace(
    go.Bar(
        x=leaderboard["model"],
        y=leaderboard["accuracy_pct"],
        text=[
            f"{value:.2f}%"
            for value in leaderboard["accuracy_pct"]
        ],
        textposition="outside",
        name="Accuracy",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Accuracy: %{y:.4f}%"
            "<extra></extra>"
        )
    ),
    row=1,
    col=1
)


# ------------------------------------------------------------
# 7. F1 SCORE COMPARISON
# ------------------------------------------------------------

fig.add_trace(
    go.Bar(
        x=leaderboard["model"],
        y=leaderboard["weighted_f1_pct"],
        name="Weighted F1",
        text=[
            f"{value:.2f}%"
            for value in leaderboard["weighted_f1_pct"]
        ],
        textposition="outside",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Weighted F1: %{y:.4f}%"
            "<extra></extra>"
        )
    ),
    row=1,
    col=2
)

fig.add_trace(
    go.Bar(
        x=leaderboard["model"],
        y=leaderboard["macro_f1_pct"],
        name="Macro F1",
        text=[
            f"{value:.2f}%"
            for value in leaderboard["macro_f1_pct"]
        ],
        textposition="outside",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Macro F1: %{y:.4f}%"
            "<extra></extra>"
        )
    ),
    row=1,
    col=2
)


# ------------------------------------------------------------
# 8. MODEL RANKING
# ------------------------------------------------------------

ranking = leaderboard.copy()

ranking["rank"] = range(
    1,
    len(ranking) + 1
)

ranking = ranking.sort_values(
    "macro_f1_pct",
    ascending=True
)

fig.add_trace(
    go.Bar(
        x=ranking["macro_f1_pct"],
        y=ranking["model"],
        orientation="h",
        text=[
            f"{value:.2f}%"
            for value in ranking["macro_f1_pct"]
        ],
        textposition="outside",
        name="Macro F1 Ranking",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Macro F1: %{x:.4f}%"
            "<extra></extra>"
        )
    ),
    row=2,
    col=1
)


# ------------------------------------------------------------
# 9. BEST MODEL INDICATOR
# ------------------------------------------------------------

fig.add_trace(
    go.Indicator(
        mode="number+delta",
        value=best_accuracy,
        number={
            "suffix": "%",
            "valueformat": ".2f"
        },
        delta={
            "reference": 80,
            "suffix": "%",
            "valueformat": ".2f"
        },
        title={
            "text": (
                f"<b>{best_model_name}</b><br>"
                "Accuracy"
            )
        }
    ),
    row=2,
    col=2
)


# ------------------------------------------------------------
# 10. AXIS CONFIGURATION
# ------------------------------------------------------------

fig.update_yaxes(
    title_text="Accuracy (%)",
    range=[0, 100],
    row=1,
    col=1
)

fig.update_yaxes(
    title_text="F1 Score (%)",
    range=[0, 100],
    row=1,
    col=2
)

fig.update_xaxes(
    title_text="Macro F1 (%)",
    range=[0, 100],
    row=2,
    col=1
)


# ------------------------------------------------------------
# 11. DASHBOARD STYLING
# ------------------------------------------------------------

fig.update_layout(
    title={
        "text": (
            "<b>URBANPULSE</b><br>"
            "Classification Model Performance Dashboard"
        ),
        "x": 0.5,
        "xanchor": "center"
    },
    height=900,
    width=1500,
    template="plotly_white",
    barmode="group",
    legend={
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "center",
        "x": 0.5
    },
    margin={
        "l": 100,
        "r": 80,
        "t": 150,
        "b": 100
    }
)


# ------------------------------------------------------------
# 12. SAVE DASHBOARD
# ------------------------------------------------------------

print("\n3. GENERATING CLASSIFICATION DASHBOARD\n")

fig.write_html(
    OUTPUT_FILE,
    include_plotlyjs=True
)

print(f"Dashboard saved: {OUTPUT_FILE}")


# ------------------------------------------------------------
# 13. FINAL SUMMARY
# ------------------------------------------------------------

print("\n========== FINAL SUMMARY ==========")
print(f"Models compared: {len(leaderboard)}")
print(f"Best model: {best_model_name}")
print(f"Best accuracy: {best_accuracy:.4f}%")
print(f"Best Macro F1: {best_macro_f1:.4f}%")
print(f"Dashboard: {OUTPUT_FILE}")
print("===================================\n")

print("PHASE 8 CLASSIFICATION VISUALIZATION COMPLETED.")

spark.stop()
