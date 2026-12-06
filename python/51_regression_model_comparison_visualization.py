
import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.evaluation import RegressionEvaluator

import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ============================================================
# URBANPULSE
# PHASE 8: REGRESSION MODEL COMPARISON VISUALIZATION
# ============================================================

print("\n========== URBANPULSE ==========")
print("PHASE 8: REGRESSION MODEL COMPARISON VISUALIZATION")
print("=================================================\n")


# ------------------------------------------------------------
# 1. SPARK SESSION
# ------------------------------------------------------------

spark = (
    SparkSession.builder
    .appName("UrbanPulse_Regression_Model_Comparison")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ------------------------------------------------------------
# 2. PATHS
# ------------------------------------------------------------

BASE_PATH = "results/machine_learning/regression"

MODEL_PATHS = {
    "Linear Regression (Clipped)": (
        f"{BASE_PATH}/linear_regression_clipped"
    ),
    "Random Forest": (
        f"{BASE_PATH}/random_forest_regressor"
    ),
    "Gradient Boosted Trees (Clipped)": (
        f"{BASE_PATH}/gbt_regressor"
    ),
    "Poisson Regression": (
        f"{BASE_PATH}/poisson_regression"
    )
}

OUTPUT_DIR = "results/visualizations"

OUTPUT_FILE = (
    f"{OUTPUT_DIR}/urbanpulse_regression_model_comparison.html"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# 3. LOAD PREDICTIONS
# ------------------------------------------------------------

print("1. LOADING REGRESSION PREDICTIONS\n")

predictions = {}

for model_name, path in MODEL_PATHS.items():

    df = spark.read.parquet(path)

    print(f"\n{model_name}")
    print(f"Records: {df.count():,}")
    print(f"Columns: {df.columns}")

    predictions[model_name] = df


# ------------------------------------------------------------
# 4. CALCULATE METRICS
# ------------------------------------------------------------

print("\n2. CALCULATING REGRESSION METRICS\n")

metrics = []

for model_name, df in predictions.items():

    evaluator = RegressionEvaluator(
        labelCol="label",
        predictionCol="prediction"
    )

    rmse = evaluator.setMetricName("rmse").evaluate(df)

    mae = evaluator.setMetricName("mae").evaluate(df)

    r2 = evaluator.setMetricName("r2").evaluate(df)

    metrics.append({
        "model": model_name,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    })

    print(f"\n{model_name}")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE:  {mae:.6f}")
    print(f"R2:   {r2:.6f}")


# ------------------------------------------------------------
# 5. PREPARE COMPARISON DATA
# ------------------------------------------------------------

print("\n3. PREPARING COMPARISON DATA\n")

metrics = sorted(
    metrics,
    key=lambda x: x["RMSE"]
)

model_names = [
    item["model"]
    for item in metrics
]

rmse_values = [
    item["RMSE"]
    for item in metrics
]

mae_values = [
    item["MAE"]
    for item in metrics
]

r2_values = [
    item["R2"]
    for item in metrics
]

best_rmse_model = metrics[0]

best_mae_model = min(
    metrics,
    key=lambda x: x["MAE"]
)

best_r2_model = max(
    metrics,
    key=lambda x: x["R2"]
)


# ------------------------------------------------------------
# 6. DASHBOARD LAYOUT
# ------------------------------------------------------------

fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=(
        "RMSE Comparison",
        "MAE Comparison",
        "R² Comparison",
        "Regression Model Summary"
    ),
    specs=[
        [{"type": "bar"}, {"type": "bar"}],
        [{"type": "bar"}, {"type": "table"}]
    ],
    vertical_spacing=0.17,
    horizontal_spacing=0.12
)


# ------------------------------------------------------------
# 7. RMSE
# ------------------------------------------------------------

fig.add_trace(
    go.Bar(
        x=model_names,
        y=rmse_values,
        text=[
            f"{value:.3f}"
            for value in rmse_values
        ],
        textposition="outside",
        name="RMSE",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "RMSE: %{y:.4f}"
            "<extra></extra>"
        )
    ),
    row=1,
    col=1
)


# ------------------------------------------------------------
# 8. MAE
# ------------------------------------------------------------

fig.add_trace(
    go.Bar(
        x=model_names,
        y=mae_values,
        text=[
            f"{value:.3f}"
            for value in mae_values
        ],
        textposition="outside",
        name="MAE",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "MAE: %{y:.4f}"
            "<extra></extra>"
        )
    ),
    row=1,
    col=2
)


# ------------------------------------------------------------
# 9. R²
# ------------------------------------------------------------

fig.add_trace(
    go.Bar(
        x=model_names,
        y=r2_values,
        text=[
            f"{value:.4f}"
            for value in r2_values
        ],
        textposition="outside",
        name="R²",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "R²: %{y:.6f}"
            "<extra></extra>"
        )
    ),
    row=2,
    col=1
)


# ------------------------------------------------------------
# 10. SUMMARY TABLE
# ------------------------------------------------------------

fig.add_trace(
    go.Table(
        header=dict(
            values=[
                "Model",
                "RMSE",
                "MAE",
                "R²"
            ],
            align="center"
        ),
        cells=dict(
            values=[
                model_names,
                [f"{x:.4f}" for x in rmse_values],
                [f"{x:.4f}" for x in mae_values],
                [f"{x:.5f}" for x in r2_values]
            ],
            align="center"
        )
    ),
    row=2,
    col=2
)


# ------------------------------------------------------------
# 11. AXIS CONFIGURATION
# ------------------------------------------------------------

fig.update_yaxes(
    title_text="Prediction Error",
    rangemode="tozero",
    row=1,
    col=1
)

fig.update_yaxes(
    title_text="Prediction Error",
    rangemode="tozero",
    row=1,
    col=2
)

fig.update_yaxes(
    title_text="R²",
    row=2,
    col=1
)


# ------------------------------------------------------------
# 12. DASHBOARD STYLING
# ------------------------------------------------------------

fig.update_layout(
    title={
        "text": (
            "<b>URBANPULSE</b><br>"
            "Regression Model Performance Dashboard"
        ),
        "x": 0.5,
        "xanchor": "center"
    },
    height=950,
    width=1600,
    template="plotly_white",
    showlegend=False,
    margin={
        "l": 100,
        "r": 80,
        "t": 150,
        "b": 100
    }
)


# ------------------------------------------------------------
# 13. SAVE DASHBOARD
# ------------------------------------------------------------

print("\n4. GENERATING REGRESSION DASHBOARD\n")

fig.write_html(
    OUTPUT_FILE,
    include_plotlyjs=True
)

print(f"Dashboard saved: {OUTPUT_FILE}")


# ------------------------------------------------------------
# 14. FINAL SUMMARY
# ------------------------------------------------------------

print("\n========== FINAL SUMMARY ==========")

print(
    f"Best RMSE: {best_rmse_model['model']} "
    f"({best_rmse_model['RMSE']:.4f})"
)

print(
    f"Best MAE: {best_mae_model['model']} "
    f"({best_mae_model['MAE']:.4f})"
)

print(
    f"Best R²: {best_r2_model['model']} "
    f"({best_r2_model['R2']:.5f})"
)

print(f"Dashboard: {OUTPUT_FILE}")

print("===================================\n")

print("PHASE 8 REGRESSION VISUALIZATION COMPLETED.")

spark.stop()
