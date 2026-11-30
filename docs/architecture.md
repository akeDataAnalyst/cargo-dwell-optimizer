# System Architecture — Air Cargo Station Performance & Dwell-Time Optimizer

## Overview

The **Air Cargo Station Performance & Dwell-Time Optimizer** is a modular Python, DuckDB, Scikit-learn, and Streamlit analytics platform built on the **Cargo 2000 Freight Tracking and Tracing** dataset (`3,942` cleaned shipments × `165` features). It ingests raw milestone logs, computes stage and station SLA metrics, classifies hub departure bottlenecks, scores late-delivery risk, and runs real-time departure dwell-reduction simulations.

---

## Repository Structure

```text
cargo-dwell-optimizer/
├── app/
│   └── app.py                        # Streamlit + Plotly + DuckDB command center & dwell simulator
├── data/
│   ├── raw/                          # Raw Cargo 2000 CSV input (git-ignored)
│   └── processed/                    # Persisted Parquet datasets & model outputs
│       ├── milestones_clean.parquet    # 3,942 cleaned shipments + 32 engineered SLA/delay features
│       ├── stage_kpis.parquet          # 8 core milestone stage SLA & percentile delay summaries
│       ├── station_kpis.parquet        # 58 qualifying departure stations (>= 10 shipments) KPIs
│       ├── bottleneck_stations.parquet # Station priority tiers & severity rankings
│       └── scored_shipments.parquet    # Baseline risk probabilities & triage tiers
├── docs/
│   ├── architecture.md               # End-to-end system architecture & data flow
│   ├── data_dictionary.md            # Plain-English glossary of Cargo 2000 & pipeline columns
│   ├── kpi_and_bottleneck_findings.md# Empirical findings across stages, legs, hops & stations
│   └── model_and_dashboard_guide.md  # Model evaluation benchmarks & dashboard usage
├── models/
│   └── delivery_risk_model.joblib    # Serialized HistGradientBoostingClassifier artifact
├── notebooks/
│   ├── 01_eda_exploration.ipynb
│   ├── 02_data_cleaning_feature_eng.ipynb
│   ├── 03_kpi_calculation.ipynb
│   ├── 04_bottleneck_analysis.ipynb
│   └── 05_predictive_model.ipynb
├── src/
│   ├── data_loader.py                # Raw file ingestion & schema checks
│   ├── preprocessing.py              # Missing token standardization & feature engineering
│   ├── kpi_calculator.py             # DuckDB SQL stage & station SLA aggregations
│   ├── analysis.py                   # Leg/hop segmentation & station bottleneck classification
│   └── model.py                      # Model training, evaluation & risk tier scoring
├── tests/
│   └── test_pipeline.py              # Pytest unit tests for KPI, analysis & modeling modules
├── .gitignore
├── README.md
└── requirements.txt