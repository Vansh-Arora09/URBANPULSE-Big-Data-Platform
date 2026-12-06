 <div align="center">

# 🌆 URBANPULSE
### THE CITY, DECODED.

**A Large-Scale Taxi Demand & Mobility Analytics Platform**

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=20&duration=2800&pause=900&color=00E5FF&center=true&vCenter=true&width=750&lines=3.87M%2B+NYC+Taxi+Records+Processed;265+Geographic+Nodes+%7C+35%2C992+Mobility+Edges;GraphX+Network+Intelligence;Machine+Learning+Demand+Prediction;Turning+Urban+Movement+Into+Insight" alt="Animated URBANPULSE introduction" />

<br/>

[![Spark](https://img.shields.io/badge/Apache_Spark-4.2.0-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Python](https://img.shields.io/badge/Python-PySpark-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scala](https://img.shields.io/badge/Scala-GraphX-DC322F?style=for-the-badge&logo=scala&logoColor=white)](https://www.scala-lang.org/)
[![MLlib](https://img.shields.io/badge/Spark-MLlib-FFB000?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org/mllib/)
[![Status](https://img.shields.io/badge/Project-Completed-00C853?style=for-the-badge)]()

<br/>

**[Explore Dashboards](#-explore-the-dashboards) · [Architecture](#-the-urbanpulse-pipeline) · [Results](#-intelligence--results) · [Run Locally](#-getting-started)**

</div>

---

## ◈ 01 — THE IDEA

Cities generate enormous amounts of mobility data every day. Hidden inside millions of taxi journeys are patterns that can reveal where demand concentrates, how locations connect, when activity peaks, and how trip demand changes over time.

**URBANPULSE** transforms NYC Yellow Taxi trip records into a structured analytics platform using Apache Spark, GraphX, and MLlib.

Instead of treating every journey as an isolated transaction, the project looks at urban mobility from three connected perspectives:

| Dimension | What it investigates |
|---|---|
| 📍 Spatial Intelligence | Where taxi demand concentrates |
| 🔗 Network Intelligence | How geographic zones connect through trips |
| 🧠 Predictive Intelligence | How hourly pickup demand can be estimated |

> **The central question:** Can millions of individual taxi journeys be transformed into meaningful insights about how a city moves?

## ◈ 02 — THE PROJECT AT A GLANCE

<div align="center">

| **3.87M+** | **265** | **35,992** | **85.05%** |
|:---:|:---:|:---:|:---:|
| Taxi records | Graph vertices | Graph edges | Best classification accuracy |

| **11** | **6** | **3** |
|:---:|:---:|:---:|
| Interactive dashboards | Prediction features | Regression approaches compared |

</div>

*Metrics represent the implemented September 2026 dataset cohort and the recorded model evaluation results. Individual analysis stages may use different validated record counts.*

## ◈ 03 — THE URBANPULSE PIPELINE

The platform follows a multi-stage workflow, moving from raw trip records to analytical and predictive outputs.

```mermaid
flowchart TD
    A["🚕 NYC TLC Yellow Taxi Dataset"] --> B["01 · Data Exploration"]
    B --> C["02 · Data Cleaning & Quality Checks"]
    C --> D["03 · Feature Engineering"]
    D --> E["04 · Spatial, Temporal & Revenue Analytics"]
    E --> F["05 · GraphX Mobility Network"]
    E --> G["06 · MLlib Demand Prediction"]
    F --> H["07 · Network Analysis"]
    G --> I["08 · Model Evaluation"]
    H --> J["Interactive Visualizations"]
    I --> J
    J --> K["URBANPULSE Insights"]
```

### The journey through the data

- **Explore:** Understand the dataset, schema, missing values, distributions, and anomalies.
- **Clean:** Apply validation checks, investigate outliers, and establish cleaning decisions.
- **Engineer:** Create temporal, trip-level, and geographic features.
- **Analyze:** Investigate demand patterns, trip behavior, route flows, and fare revenue.
- **Connect:** Construct a zone-to-zone mobility graph and study its network structure.
- **Predict:** Train and compare regression and classification models.
- **Visualize:** Present analytical findings through interactive HTML dashboards.

## ◈ 04 — TECHNOLOGY STACK

| Technology | Role in the project |
|---|---|
| Apache Spark 4.2.0 | Distributed data-processing framework |
| PySpark | Data exploration, transformation, analytics, and ML workflows |
| Spark GraphX | Geographic mobility network construction and graph algorithms |
| Scala 2.13.18 | GraphX implementation |
| Spark MLlib | Regression and classification |
| Python 3.14.7 | Analysis and visualization scripts |
| Java 17.0.20 | Spark runtime |
| Plotly | Interactive analytical visualizations |
| PyVis / vis-network | Network visualization |
| Parquet | Columnar dataset storage |

## ◈ 05 — INTELLIGENCE & RESULTS

### 📍 A. Spatial demand intelligence

The spatial analysis identifies the concentration of taxi pickups across New York City boroughs.

| Borough | Share of pickups |
|---|---:|
| Manhattan | **87.27%** |
| Queens | **8.93%** |
| Brooklyn | **3.13%** |

Manhattan accounts for the largest share of observed pickup activity in the selected dataset.

### 🔗 B. GraphX mobility intelligence

The geographic mobility network represents taxi movement between pickup and drop-off zones.

| Network characteristic | Result |
|---|---:|
| Geographic vertices | 265 |
| Directed aggregated edges | 35,992 |
| Vertices with incoming and outgoing connectivity | 261 |
| Isolated/singleton zones identified | 103, 104, 110 |

Implemented analyses include:

- Connected Components
- Community Detection
- Network Centrality
- Weighted Route Analysis
- Connectivity Investigation

### 🧠 C. Machine learning intelligence

Hourly pickup demand prediction uses six engineered input features:

1. `pickup_hour`
2. `PULocationID`
3. `pickup_day_of_week`
4. `is_weekend`
5. `previous_hour_demand`
6. `previous_day_demand`

**Regression**

Multiple regression approaches were trained and compared using RMSE, MAE, and R².

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Gradient-Boosted Tree (clipped) | 14.2786 | 4.9016 | 0.9396 |
| Linear Regression (clipped) | 14.3777 | 5.0413 | 0.9387 |
| Random Forest | 14.7073 | 4.8154 | 0.9359 |

**Classification**

Demand was grouped into four categories:

| Category | Pickup count |
|---|---|
| Low | 0–1 |
| Medium | >1–7 |
| High | >7–66 |
| Very High | >66 |

**Best recorded classification result — Random Forest with VectorIndexer**

| Evaluation metric | Result |
|---|---:|
| Accuracy | **85.0521%** |
| Weighted F1 | **84.6008%** |
| Macro F1 | **81.0177%** |

The model results are based on the held-out test dataset, with 37,584 test records.

## ◈ 06 — EXPLORE THE DASHBOARDS

The repository contains 11 standalone interactive HTML visualizations.

<div align="center">

| Dashboard | Explore |
|---|---|
| Overall Mobility Network | [Open HTML](results/visualizations/urbanpulse_overall_network.html) |
| Busiest Taxi Routes | [Open HTML](results/visualizations/urbanpulse_busiest_routes.html) |
| Connected Components | [Open HTML](results/visualizations/urbanpulse_connected_components.html) |
| Geographic Demand | [Open HTML](results/visualizations/urbanpulse_geographic_demand.html) |
| Temporal Demand | [Open HTML](results/visualizations/urbanpulse_temporal_demand.html) |
| Revenue Analytics | [Open HTML](results/visualizations/urbanpulse_revenue_analytics.html) |
| Classification Performance | [Open HTML](results/visualizations/urbanpulse_classification_performance.html) |
| Regression Model Comparison | [Open HTML](results/visualizations/urbanpulse_regression_model_comparison.html) |
| Class-wise Classification | [Open HTML](results/visualizations/urbanpulse_class_wise_classification.html) |
| Daily Classification Stability | [Open HTML](results/visualizations/urbanpulse_daily_classification_stability.html) |
| ML Results Integration | [Open HTML](results/visualizations/urbanpulse_ml_results_integration_dashboard.html) |

</div>

*Download an HTML file and open it in a browser to explore the visualization. Some dashboards may require an internet connection for externally hosted visualization libraries.*

## ◈ 07 — PROJECT STRUCTURE

```text
URBANPULSE/
│
├── python/
│   ├── 01_data_exploration.py
│   ├── 02_data_cleaning.py
│   ├── 03_data_quality_flags.py
│   ├── ...
│   └── 61_verify_final_regression_leaderboard.py
│
├── scala/
│   └── graphx/
│       ├── UrbanPulseGraph.scala
│       ├── UrbanPulseCentralityAnalysis.scala
│       ├── UrbanPulseCommunityDetection.scala
│       ├── UrbanPulseConnectedComponents.scala
│       ├── UrbanPulseConnectivityInvestigation.scala
│       └── UrbanPulseWeightedAnalysis.scala
│
├── results/
│   └── visualizations/
│       ├── urbanpulse_overall_network.html
│       ├── urbanpulse_geographic_demand.html
│       ├── urbanpulse_temporal_demand.html
│       └── ...
│
├── screenshots/
│   ├── phase1_*
│   ├── phase2_*
│   ├── phase3_*
│   └── ...
│
├── report/
│   ├── phase2_cleaning_decisions.md
│   ├── phase3_feature_engineering_decisions.md
│   └── phase7_04_final_classification_leaderboard.txt
│
├── lib/
└── .gitignore
```

## ◈ 08 — GETTING STARTED

### Prerequisites

- Windows or a compatible operating system
- Java 17
- Python environment compatible with the selected PySpark release
- Apache Spark 4.2.0
- Scala 2.13.18 for the GraphX components

### 1. Clone the repository

```bash
git clone https://github.com/Vansh-Arora09/URBANPULSE-Big-Data-Platform.git
cd URBANPULSE-Big-Data-Platform
```

### 2. Obtain the dataset

The original taxi dataset is not stored in this repository because of its size.

Download the September 2026 Yellow Taxi Parquet file from the official NYC TLC trip record portal:

**[NYC TLC — Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)**

Place the downloaded data in the project's expected raw dataset directory and check the input paths in the scripts before execution.

### 3. Verify the environment

```bash
java -version
python --version
spark-shell --version
pyspark --version
```

### 4. Run the analysis

The Python scripts are numbered to reflect the project's implementation stages. Review the script inputs and dependencies before running individual stages.

```bash
python python/01_data_exploration.py
```

Continue with the required scripts in their intended sequence, adjusting file paths and Spark configuration for your environment.

*Note: This repository shares source code, selected project documentation, screenshots, and HTML visualizations. Large raw datasets, generated Parquet outputs, and saved model artifacts are excluded.*

## ◈ 09 — DATA SOURCE & SCOPE

**Dataset:** NYC TLC Yellow Taxi Trip Records  
**Selected cohort:** September 2026  
**Original source file:** `yellow_tripdata_2026-09.parquet`  
**Selected cohort size:** 3,876,022 records  
**Original columns:** 21

Official data source:

[New York City Taxi & Limousine Commission — Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

The selected cohort was validated and processed through a sequence of data-quality, cleaning, and feature-engineering stages. Different downstream analyses may operate on different validated subsets.

## ◈ 10 — PROJECT DOCUMENTATION

The repository includes:

- Python implementation scripts
- Scala GraphX source files
- Interactive HTML dashboards
- Phase-wise execution screenshots
- Data-cleaning and feature-engineering decision notes
- Selected model evaluation results

The screenshots document important implementation and validation milestones across the project.

## ◈ 11 — WHAT THIS PROJECT DEMONSTRATES

URBANPULSE brings together several big-data engineering concepts in one implementation:

- Processing millions of structured records with Spark and PySpark
- Data validation, anomaly investigation, and feature engineering
- Geographic network construction with GraphX
- Graph algorithms and mobility-flow analysis
- Regression and classification with Spark MLlib
- Model comparison and metric-based evaluation
- Interactive visualization of analytical results

The project was executed in a local Spark environment. It demonstrates large-scale data-processing workflows and graph and machine-learning techniques without claiming a production multi-node deployment.

## ◈ 12 — THE FINAL SIGNAL

<div align="center">

### FROM MILLIONS OF TRIPS TO A CONNECTED VIEW OF THE CITY.

**URBANPULSE** is an exploration of how data engineering, graph analytics, and machine learning can work together to understand urban mobility.

<br/>

**THE CITY MOVES. THE DATA SPEAKS.**

<br/>

[![GitHub](https://img.shields.io/badge/Repository-URBANPULSE-181717?style=for-the-badge&logo=github)](https://github.com/Vansh-Arora09/URBANPULSE-Big-Data-Platform)

<sub>Built with Apache Spark · PySpark · GraphX · MLlib · Python · Scala</sub>

</div>
