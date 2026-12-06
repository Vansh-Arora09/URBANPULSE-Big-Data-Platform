
import os
import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots
from pyspark.sql import SparkSession


# ============================================================
# URBANPULSE
# PHASE 8: MACHINE LEARNING RESULTS INTEGRATION DASHBOARD
# ============================================================

BASE = "results/machine_learning"

REGRESSION_PATH = (
    f"{BASE}/regression/final_regression_leaderboard/overall"
)

CLASSIFICATION_PATH = (
    f"{BASE}/classification/final_classification_leaderboard/overall"
)

CLASS_METRICS_PATH = (
    f"{BASE}/classification/final_classification_leaderboard/class_metrics"
)

DAILY_PATH = (
    f"{BASE}/classification/final_classification_leaderboard/daily"
)

OUTPUT_PATH = (
    "results/visualizations/"
    "urbanpulse_ml_results_integration_dashboard.html"
)

os.makedirs("results/visualizations", exist_ok=True)


# ------------------------------------------------------------
# 1. START SPARK
# ------------------------------------------------------------

spark = (
    SparkSession.builder
    .appName("UrbanPulse_ML_Integration_Dashboard")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\n========== URBANPULSE ==========")
print("PHASE 8: ML RESULTS INTEGRATION DASHBOARD")
print("============================================\n")


# ------------------------------------------------------------
# 2. LOAD ALL FOUR DATASETS
# ------------------------------------------------------------

print("1. LOADING MACHINE LEARNING RESULTS")

regression_df = spark.read.parquet(REGRESSION_PATH)
classification_df = spark.read.parquet(CLASSIFICATION_PATH)
class_metrics_df = spark.read.parquet(CLASS_METRICS_PATH)
daily_df = spark.read.parquet(DAILY_PATH)

print("Regression leaderboard:", regression_df.count())
print("Classification leaderboard:", classification_df.count())
print("Class-wise metrics:", class_metrics_df.count())
print("Daily classification metrics:", daily_df.count())


# ------------------------------------------------------------
# 3. CONVERT DATA TO PANDAS
# ------------------------------------------------------------

print("\n2. PREPARING VISUALIZATION DATA")

regression = regression_df.toPandas()
classification = classification_df.toPandas()
class_metrics = class_metrics_df.toPandas()
daily = daily_df.toPandas()

daily["pickup_date"] = pd.to_datetime(daily["pickup_date"])

print("Regression records:", len(regression))
print("Classification records:", len(classification))
print("Class-wise records:", len(class_metrics))
print("Daily records:", len(daily))


# ------------------------------------------------------------
# 4. PREPARE REGRESSION MODEL RESULTS
# ------------------------------------------------------------

print("\n3. PREPARING REGRESSION COMPARISON")

reg_row = regression.iloc[0]

regression_results = pd.DataFrame([
    {
        "Model": "Linear Regression (Clipped)",
        "MAE": reg_row["lr_mae"],
        "RMSE": reg_row["lr_rmse"],
        "R2": 0.9387377
    },
    {
        "Model": "Random Forest",
        "MAE": reg_row["rf_mae"],
        "RMSE": reg_row["rf_rmse"],
        "R2": 0.9358974
    },
    {
        "Model": "GBT (Clipped)",
        "MAE": reg_row["gbt_mae"],
        "RMSE": reg_row["gbt_rmse"],
        "R2": 0.939580
    },
    {
        "Model": "Poisson Regression",
        "MAE": reg_row["poisson_mae"],
        "RMSE": reg_row["poisson_rmse"],
        "R2": -0.343017
    }
])

best_rmse = regression_results.loc[
    regression_results["RMSE"].idxmin()
]

best_mae = regression_results.loc[
    regression_results["MAE"].idxmin()
]

best_r2 = regression_results.loc[
    regression_results["R2"].idxmax()
]

print("Best RMSE:", best_rmse["Model"])
print("Best MAE:", best_mae["Model"])
print("Best R2:", best_r2["Model"])


# ------------------------------------------------------------
# 5. PREPARE CLASSIFICATION RESULTS
# ------------------------------------------------------------

print("\n4. PREPARING CLASSIFICATION COMPARISON")

classification = classification.sort_values(
    "accuracy",
    ascending=False
)

best_classifier = classification.iloc[0]

print("Best classification model:", best_classifier["model"])
print("Accuracy:", round(best_classifier["accuracy"], 4))
print("Weighted F1:", round(best_classifier["weighted_f1"], 4))
print("Macro F1:", round(best_classifier["macro_f1"], 4))


# ------------------------------------------------------------
# 6. PREPARE CLASS-WISE RESULTS
# ------------------------------------------------------------

print("\n5. PREPARING CLASS-WISE PERFORMANCE")

class_metrics = class_metrics.sort_values(
    ["class_label", "model"]
)

classes = ["Low", "Medium", "High", "Very High"]

class_metrics["class_name"] = pd.Categorical(
    class_metrics["class_name"],
    categories=classes,
    ordered=True
)

class_metrics = class_metrics.sort_values(
    ["class_name", "model"]
)

medium_metrics = class_metrics[
    class_metrics["class_name"] == "Medium"
]

one_hot_medium = medium_metrics[
    medium_metrics["model"] == "Random Forest - One Hot"
]

print("Demand classes:", class_metrics["class_name"].nunique())
print("Class-wise records:", len(class_metrics))

if len(one_hot_medium) > 0:
    print(
        "One Hot Medium F1:",
        round(one_hot_medium.iloc[0]["f1_score"], 4)
    )


# ------------------------------------------------------------
# 7. PREPARE DAILY STABILITY RESULTS
# ------------------------------------------------------------

print("\n6. PREPARING DAILY STABILITY RESULTS")

daily = daily.sort_values(
    ["pickup_date", "model"]
)

daily_summary = (
    daily.groupby("model")
    .agg(
        average_accuracy=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        average_weighted_f1=("weighted_f1", "mean"),
        average_macro_f1=("macro_f1", "mean")
    )
    .reset_index()
    .sort_values("average_accuracy", ascending=False)
)

print("Testing days:", daily["pickup_date"].nunique())

for _, row in daily_summary.iterrows():
    print(
        f"{row['model']}: "
        f"Average accuracy={row['average_accuracy']:.4f}, "
        f"Std Dev={row['accuracy_std']:.4f}"
    )


# ------------------------------------------------------------
# 8. REGRESSION MAE AND RMSE CHART
# ------------------------------------------------------------

print("\n7. GENERATING REGRESSION VISUALIZATION")

regression_fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Mean Absolute Error", "Root Mean Squared Error")
)

regression_fig.add_trace(
    go.Bar(
        x=regression_results["Model"],
        y=regression_results["MAE"],
        name="MAE",
        text=regression_results["MAE"].round(2),
        textposition="outside"
    ),
    row=1,
    col=1
)

regression_fig.add_trace(
    go.Bar(
        x=regression_results["Model"],
        y=regression_results["RMSE"],
        name="RMSE",
        text=regression_results["RMSE"].round(2),
        textposition="outside"
    ),
    row=1,
    col=2
)

regression_fig.update_layout(
    title="Regression Model Performance Comparison",
    template="plotly_white",
    height=550,
    showlegend=False
)

regression_fig.update_xaxes(tickangle=-20)


# ------------------------------------------------------------
# 9. CLASSIFICATION LEADERBOARD CHART
# ------------------------------------------------------------

print("\n8. GENERATING CLASSIFICATION VISUALIZATION")

classification_fig = go.Figure()

for metric, label in [
    ("accuracy", "Accuracy"),
    ("weighted_f1", "Weighted F1"),
    ("macro_f1", "Macro F1")
]:

    classification_fig.add_trace(
        go.Bar(
            x=classification["model"],
            y=classification[metric],
            name=label,
            text=classification[metric].round(3),
            textposition="outside"
        )
    )

classification_fig.update_layout(
    title="Classification Model Leaderboard",
    template="plotly_white",
    barmode="group",
    height=550,
    yaxis=dict(
        title="Score",
        range=[0, 1.12]
    ),
    xaxis_title="Classification Model"
)


# ------------------------------------------------------------
# 10. CLASS-WISE F1 COMPARISON
# ------------------------------------------------------------

print("\n9. GENERATING CLASS-WISE VISUALIZATION")

class_fig = go.Figure()

for model in sorted(class_metrics["model"].unique()):

    model_data = class_metrics[
        class_metrics["model"] == model
    ].sort_values("class_name")

    class_fig.add_trace(
        go.Bar(
            x=model_data["class_name"].astype(str),
            y=model_data["f1_score"],
            name=model,
            text=model_data["f1_score"].round(3),
            textposition="outside"
        )
    )

class_fig.update_layout(
    title="Class-wise F1-Score Comparison",
    template="plotly_white",
    barmode="group",
    height=550,
    yaxis=dict(
        title="F1-Score",
        range=[0, 1.12]
    ),
    xaxis_title="Demand Category"
)


# ------------------------------------------------------------
# 11. DAILY CLASSIFICATION STABILITY
# ------------------------------------------------------------

print("\n10. GENERATING DAILY STABILITY VISUALIZATION")

daily_fig = make_subplots(
    rows=3,
    cols=1,
    subplot_titles=(
        "Daily Accuracy",
        "Daily Weighted F1",
        "Daily Macro F1"
    ),
    vertical_spacing=0.12
)

for metric, row_number in [
    ("accuracy", 1),
    ("weighted_f1", 2),
    ("macro_f1", 3)
]:

    for model in sorted(daily["model"].unique()):

        model_data = daily[
            daily["model"] == model
        ]

        daily_fig.add_trace(
            go.Scatter(
                x=model_data["pickup_date"],
                y=model_data[metric],
                mode="lines+markers",
                name=model,
                legendgroup=model,
                showlegend=(row_number == 1)
            ),
            row=row_number,
            col=1
        )

    daily_fig.update_yaxes(
        title_text="Score",
        range=[0, 1],
        row=row_number,
        col=1
    )

daily_fig.update_layout(
    title="Daily Classification Model Stability",
    template="plotly_white",
    height=1000,
    hovermode="x unified"
)


# ------------------------------------------------------------
# 12. BUILD INTEGRATED HTML DASHBOARD
# ------------------------------------------------------------

print("\n11. BUILDING INTEGRATED DASHBOARD")

regression_html = regression_fig.to_html(
    full_html=False,
    include_plotlyjs=True
)

classification_html = classification_fig.to_html(
    full_html=False,
    include_plotlyjs=False
)

class_html = class_fig.to_html(
    full_html=False,
    include_plotlyjs=False
)

daily_html = daily_fig.to_html(
    full_html=False,
    include_plotlyjs=False
)


# ------------------------------------------------------------
# 13. KEY FINDINGS
# ------------------------------------------------------------

findings_html = f"""
<div class="findings">
    <h2>Key Machine Learning Findings</h2>

    <div class="finding-grid">

        <div class="finding">
            <h3>Regression: Best RMSE</h3>
            <p>{best_rmse['Model']}</p>
            <strong>{best_rmse['RMSE']:.4f}</strong>
        </div>

        <div class="finding">
            <h3>Regression: Best MAE</h3>
            <p>{best_mae['Model']}</p>
            <strong>{best_mae['MAE']:.4f}</strong>
        </div>

        <div class="finding">
            <h3>Best Classifier</h3>
            <p>{best_classifier['model']}</p>
            <strong>{best_classifier['accuracy'] * 100:.2f}% Accuracy</strong>
        </div>

        <div class="finding">
            <h3>Testing Observations</h3>
            <p>Regression and classification</p>
            <strong>{int(reg_row['records']):,}</strong>
        </div>

    </div>

    <h3>Model Evaluation Insights</h3>

    <ul>
        <li>GBT achieved the best regression RMSE and R².</li>
        <li>Random Forest achieved the lowest regression MAE.</li>
        <li>VectorIndexer Random Forest achieved the highest
            overall classification performance.</li>
        <li>Medium demand is the most difficult classification category.</li>
        <li>One Hot Random Forest recorded zero F1-score for Medium demand.</li>
        <li>VectorIndexer Random Forest led all three daily
            classification metrics on all six testing days.</li>
        <li>Logistic Regression had the lowest daily accuracy
            standard deviation among the three classifiers.</li>
    </ul>

    <p class="note">
        Evaluation period: September 25–30, 2026.
        Classification and regression metrics are evaluated separately.
        Regression R² values are carried forward from the verified
        model evaluation results.
    </p>
</div>
"""


# ------------------------------------------------------------
# 14. FINAL HTML DOCUMENT
# ------------------------------------------------------------

html = f"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport"
content="width=device-width, initial-scale=1.0">

<title>URBANPULSE - ML Results Dashboard</title>

<style>

body {{
    margin: 0;
    padding: 0;
    font-family: Arial, sans-serif;
    background: #f3f5f9;
    color: #202938;
}}

header {{
    background: #172b4d;
    color: white;
    padding: 35px 25px;
    text-align: center;
}}

header h1 {{
    margin: 0;
    font-size: 34px;
    letter-spacing: 2px;
}}

header p {{
    margin-bottom: 0;
    color: #d8e2f0;
}}

main {{
    max-width: 1450px;
    margin: auto;
    padding: 25px;
}}

.section {{
    background: white;
    margin-bottom: 28px;
    padding: 22px;
    border-radius: 10px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06);
}}

.section h2 {{
    color: #172b4d;
    border-bottom: 2px solid #e6ebf2;
    padding-bottom: 12px;
}}

.finding-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 15px;
    margin: 20px 0;
}}

.finding {{
    background: #eef3f9;
    padding: 18px;
    border-radius: 8px;
}}

.finding h3 {{
    font-size: 15px;
    margin-top: 0;
}}

.finding strong {{
    font-size: 23px;
    color: #174a7e;
}}

.finding p {{
    min-height: 35px;
}}

.note {{
    background: #f3f5f9;
    padding: 14px;
    border-left: 4px solid #526b8a;
    line-height: 1.6;
}}

footer {{
    text-align: center;
    padding: 25px;
    background: #172b4d;
    color: white;
}}

@media(max-width: 650px) {{
    main {{
        padding: 10px;
    }}

    header h1 {{
        font-size: 25px;
    }}
}}

</style>

</head>

<body>

<header>
    <h1>URBANPULSE</h1>
    <p>Distributed Urban Mobility Analytics Platform</p>
    <p>Integrated Machine Learning Results Dashboard</p>
</header>

<main>

    <div class="section">
        <h2>Project Evaluation Overview</h2>
        <p>
            Consolidated analysis of demand prediction and demand
            classification models using the September 2026
            temporal holdout dataset.
        </p>
        <p>
            Regression observations: {int(reg_row['records']):,}
            &nbsp; | &nbsp;
            Classification observations: {int(best_classifier['total_predictions']):,}
            &nbsp; | &nbsp;
            Classification models: {len(classification)}
            &nbsp; | &nbsp;
            Regression models: {len(regression_results)}
        </p>
    </div>

    <div class="section">
        {findings_html}
    </div>

    <div class="section">
        <h2>01. Regression Model Comparison</h2>
        {regression_html}
    </div>

    <div class="section">
        <h2>02. Classification Model Leaderboard</h2>
        {classification_html}
    </div>

    <div class="section">
        <h2>03. Class-wise Classification Performance</h2>
        {class_html}
    </div>

    <div class="section">
        <h2>04. Daily Classification Stability</h2>
        {daily_html}
    </div>

</main>

<footer>
    URBANPULSE | Machine Learning Evaluation
    <br>
    Big Data Analytics Project | September 2026 Dataset
</footer>

</body>
</html>
"""


# ------------------------------------------------------------
# 15. SAVE DASHBOARD
# ------------------------------------------------------------

print("\n12. SAVING INTEGRATED DASHBOARD")

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write(html)


print("\n========== FINAL SUMMARY ==========")

print("Regression models:", len(regression_results))
print("Classification models:", len(classification))
print("Demand categories:", len(classes))
print("Daily testing dates:", daily["pickup_date"].nunique())

print("\nBest regression RMSE:", best_rmse["Model"])
print("Best regression MAE:", best_mae["Model"])
print("Best classification model:", best_classifier["model"])

print("\nDashboard saved:", OUTPUT_PATH)

print("\nPHASE 8 ML INTEGRATION DASHBOARD COMPLETED.")
print("============================================")

spark.stop()
