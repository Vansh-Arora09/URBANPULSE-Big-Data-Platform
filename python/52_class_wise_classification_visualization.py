
import os
import pandas as pd
from pyspark.sql import SparkSession
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# URBANPULSE
# PHASE 8: CLASS-WISE CLASSIFICATION PERFORMANCE VISUALIZATION
# ============================================================

BASE_PATH = "results/machine_learning/classification/final_classification_leaderboard"

INPUT_PATH = f"{BASE_PATH}/class_metrics"

OUTPUT_PATH = (
    "results/visualizations/"
    "urbanpulse_class_wise_classification.html"
)

CLASS_ORDER = ["Low", "Medium", "High", "Very High"]

MODEL_ORDER = [
    "Multinomial Logistic Regression",
    "Random Forest - One Hot",
    "Random Forest - VectorIndexer"
]

MODEL_COLORS = {
    "Multinomial Logistic Regression": "#3498DB",
    "Random Forest - One Hot": "#E67E22",
    "Random Forest - VectorIndexer": "#2ECC71"
}


# ============================================================
# SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("UrbanPulse_ClassWise_Classification_Visualization")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


print("\n========== URBANPULSE ==========")
print("PHASE 8: CLASS-WISE CLASSIFICATION VISUALIZATION")
print("=================================================\n")


# ============================================================
# 1. LOAD CLASSIFICATION METRICS
# ============================================================

print("1. LOADING CLASSIFICATION METRICS")

df = spark.read.parquet(INPUT_PATH)

print("Total records:", df.count())

pdf = df.toPandas()

pdf["class_name"] = pdf["class_name"].astype(str)
pdf["model"] = pdf["model"].astype(str)

pdf["class_name"] = pd.Categorical(
    pdf["class_name"],
    categories=CLASS_ORDER,
    ordered=True
)

pdf["model"] = pd.Categorical(
    pdf["model"],
    categories=MODEL_ORDER,
    ordered=True
)

pdf = pdf.sort_values(
    ["class_name", "model"]
)

print("Models:", len(MODEL_ORDER))
print("Demand classes:", len(CLASS_ORDER))


# ============================================================
# 2. PREPARE CLASS-WISE PERFORMANCE DATA
# ============================================================

print("\n2. PREPARING CLASS-WISE PERFORMANCE DATA")

metrics = [
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1_score", "F1-Score")
]

for column, metric_name in metrics:

    print(f"\n{metric_name}:")

    summary = (
        pdf.groupby("class_name", observed=False)
        .apply(
            lambda group: group.loc[
                group[column].idxmax(),
                ["model", column]
            ],
            include_groups=False
        )
    )

    for class_name, row in summary.iterrows():

        print(
            f"{class_name}: "
            f"{row['model']} "
            f"({row[column]:.4f})"
        )


# ============================================================
# 3. CREATE DASHBOARD LAYOUT
# ============================================================

print("\n3. CREATING CLASS-WISE COMPARISON DASHBOARD")

fig = make_subplots(
    rows=2,
    cols=2,

    subplot_titles=(
        "Precision by Demand Class",
        "Recall by Demand Class",
        "F1-Score by Demand Class",
        "Test Sample Distribution"
    ),

    vertical_spacing=0.16,
    horizontal_spacing=0.12
)


# ============================================================
# 4. PRECISION, RECALL AND F1-SCORE CHARTS
# ============================================================

chart_positions = {
    "precision": (1, 1),
    "recall": (1, 2),
    "f1_score": (2, 1)
}

for metric_column, metric_name in metrics:

    row, col = chart_positions[metric_column]

    for model in MODEL_ORDER:

        model_data = pdf[
            pdf["model"] == model
        ]

        fig.add_trace(

            go.Bar(
                x=model_data["class_name"].astype(str),
                y=model_data[metric_column],

                name=model,

                marker_color=MODEL_COLORS[model],

                legendgroup=model,

                showlegend=(metric_column == "precision"),

                text=[
                    f"{value:.2f}"
                    for value in model_data[metric_column]
                ],

                textposition="outside",

                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"Model: {model}<br>"
                    f"{metric_name}: %{{y:.4f}}"
                    "<extra></extra>"
                )
            ),

            row=row,
            col=col
        )

    fig.update_yaxes(
        title_text=metric_name,
        range=[0, 1.12],
        tickformat=".0%",
        row=row,
        col=col
    )


# ============================================================
# 5. CLASS DISTRIBUTION CHART
# ============================================================

print("\n4. ADDING CLASS DISTRIBUTION")

support_data = (
    pdf[
        ["class_name", "support"]
    ]
    .drop_duplicates("class_name")
    .sort_values("class_name")
)

fig.add_trace(

    go.Bar(
        x=support_data["class_name"].astype(str),
        y=support_data["support"],

        name="Test Records",

        marker_color="#8E44AD",

        text=support_data["support"].apply(
            lambda value: f"{value:,}"
        ),

        textposition="outside",

        hovertemplate=(
            "<b>%{x}</b><br>"
            "Test Records: %{y:,}"
            "<extra></extra>"
        ),

        showlegend=False
    ),

    row=2,
    col=2
)

fig.update_yaxes(
    title_text="Number of Test Records",
    row=2,
    col=2
)


# ============================================================
# 6. DASHBOARD FORMATTING
# ============================================================

fig.update_layout(

    title={
        "text": (
            "URBANPULSE | Class-Wise Classification "
            "Performance Analysis"
        ),
        "x": 0.5,
        "xanchor": "center"
    },

    template="plotly_white",

    height=950,

    width=1500,

    barmode="group",

    bargap=0.20,

    bargroupgap=0.08,

    legend={
        "title": "Classification Models",
        "orientation": "h",
        "y": 1.08,
        "x": 0.5,
        "xanchor": "center"
    },

    margin={
        "l": 80,
        "r": 60,
        "t": 150,
        "b": 80
    },

    font={
        "family": "Arial",
        "size": 12
    }
)


# ============================================================
# 7. SAVE INTERACTIVE DASHBOARD
# ============================================================

print("\n5. SAVING CLASS-WISE PERFORMANCE DASHBOARD")

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

fig.write_html(
    OUTPUT_PATH,
    include_plotlyjs=True
)

print("Dashboard saved:", OUTPUT_PATH)


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n========== FINAL SUMMARY ==========")

print("Classification models:", len(MODEL_ORDER))
print("Demand categories:", len(CLASS_ORDER))
print("Total class-wise records:", len(pdf))

print("\nImportant observation:")

medium_onehot = pdf[
    (pdf["model"] == "Random Forest - One Hot")
    & (pdf["class_name"] == "Medium")
]

if not medium_onehot.empty:

    score = medium_onehot.iloc[0]["f1_score"]

    print(
        "Random Forest - One Hot Medium F1:",
        f"{score:.4f}"
    )

    if score == 0:
        print(
            "WARNING: The One Hot model has failed "
            "to correctly identify the Medium class."
        )

print("\nDashboard:", OUTPUT_PATH)

print("\nPHASE 8 CLASS-WISE VISUALIZATION COMPLETED.")

print("===================================\n")

spark.stop()
