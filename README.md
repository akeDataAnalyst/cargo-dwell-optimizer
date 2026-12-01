# **Air Cargo Station Performance & Dwell-Time Optimizer**
[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-brightgreen)](https://cargo-dwell-optimizer-dkzcbiprg8tora65djkzkk.streamlit.app/)

## **Description**

An end-to-end air cargo telemetry, bottleneck diagnostics, and predictive risk analytics platform built on the Cargo 2000 Freight Tracking and Tracing** dataset (`3,942` cleaned shipments across `165` engineered features). The system combines modular Python data pipelines, DuckDB SQL analytical aggregations, Scikit-learn late-delivery risk modeling, and an interactive Streamlit + Plotly command center to pinpoint station dwell bottlenecks and prioritize high-risk cargo before SLA breaches occur.

---

## **Problem**

Air cargo networks rely on tightly synchronized handoffs across acceptance (`RCS`), departure (`DEP`), freight arrival (`RCF`), and final delivery (`DLV`) milestones. Analysis of the Cargo 2000 network reveals severe operational friction hidden behind aggregate delivery averages:

- **Systemic departure bottlenecks:** First-leg departures fail planned SLA targets at **86.53%** on incoming legs (`i1_dep_1`, median delay `305.00`) and **89.42%** on outgoing legs (`o_dep_1`, median delay `403.00`).
- **Severe right-tail delivery exposure:** While **70.40%** of shipments meet final delivery SLAs (`o_dlv`), the remaining **29.60%** (`1,167` shipments) suffer extreme tail delays (`P90 = 4,606.50`), driven by multi-hop connections and concentrated hub congestion.
- **Uneven station performance:** Across `58` active departure stations (`>= 10` shipments), delay severity clusters heavily in specific hubs—such as Station `149` (`933.00` median departure delay, `100%` late) and high-volume hubs `456` (`141` shipments, `96.45%` late) and `349` (`160` shipments, `92.50%` late).

---

## **Solution**

The **Air Cargo Station Performance & Dwell-Time Optimizer** translates raw milestone logs into proactive station and shipment-level interventions across five modular stages:

1. **Automated Data Cleaning & Feature Engineering (`src/preprocessing.py`):** Standardizes missing `?` tokens, validates shipment completeness (`3,942` valid records), and engineers `32` milestone delay offsets and SLA compliance flags (`data/processed/milestones_clean.parquet`).
2. **DuckDB Multi-Stage & Station KPI Engine (`src/kpi_calculator.py`):** Computes on-time SLA rates, median/mean/P90 delay distributions, and station bottleneck rankings across `8` core stages and `58` qualifying stations (`stage_kpis.parquet`, `station_kpis.parquet`).
3. **Root-Cause & Bottleneck Diagnostics (`src/analysis.py`):** Segments delay propagation by leg count (`1–3` legs), hop count (`i1_hops`, `o_hops`), and station code, classifying stations into **Critical Departure Bottleneck (`14`)**, **High Dwell / Tail Risk (`27`)**, and **Monitor / Standard (`17`)** (`bottleneck_stations.parquet`).
4. **Late-Delivery Risk Prediction (`src/model.py`):** Evaluates `HistGradientBoostingClassifier` (`0.8051` ROC-AUC, `0.6401` PR-AUC, `0.7063` precision) against `LogisticRegression` (`0.7706` ROC-AUC) to assign calibrated risk probabilities and operational tiers (`models/delivery_risk_model.joblib`, `scored_shipments.parquet`).
5. **Interactive Operations Command Center (`app/app.py`):** Provides real-time DuckDB filtering by leg count, departure station, and risk threshold across three views: **Stage SLA & Bottlenecks**, **Station Priority Matrix**, and **Shipment Risk Queue**.

---

## **Tech Stack**

- **Language & Core Data Processing:** Python, Pandas, NumPy, PyArrow (Parquet)
- **Analytical Query Engine:** DuckDB (in-memory SQL aggregations and dashboard filtering)
- **Machine Learning & Serialization:** Scikit-learn (`HistGradientBoostingClassifier`, `LogisticRegression`, `ColumnTransformer`, `Pipeline`), Joblib
- **Visualization & Web Application:** Streamlit, Plotly Express, Matplotlib, Seaborn
- **Testing & Documentation:** Pytest, Markdown (`docs/`)

---

## **Recommendations**

1. **Target Departure Gate & Ramp Turnaround at the 14 Critical Stations:** Focus immediate SLA audits, ground-handling resource allocation, and cut-off enforcement on the `14` **Critical Departure Bottleneck** stations—prioritizing high-volume hubs **456** (`141` shipments), **349** (`160` shipments), **281** (`83` shipments), **233** (`68` shipments), and **597** (`60` shipments) to capture maximum network-wide delay reduction.
2. **Protect Buffer Slack on Multi-Leg & Multi-Hop Routings:** Two-hop incoming shipments (`i1_hops = 2`) experience a **33.53%** late-delivery rate compared to **27.92%** for single-hop shipments due to narrower schedule recovery slack. Enforce priority ramp transfers and tighter dwell alerts on multi-hop connections.
3. **Deploy Tier-Based Shipment Triage Using Model Risk Scores:** Integrate the `HistGradientBoostingClassifier` risk queue into daily station control workflows:
   - **High Risk (`prob > 0.65`, `15.73%` of volume):** Trigger immediate expediting and proactive customer alerts (**96.13%** actual late rate).
   - **Medium Risk (`0.35 < prob <= 0.65`, `16.67%` of volume):** Flag for transfer monitoring and secondary flight protection (**67.58%** actual late rate).
   - **Low Risk (`prob <= 0.35`, `67.61%` of volume):** Maintain standard automated handling (**4.77%** actual late rate).

---

### **Developed by Aklilu Abera Dana | Data Analyst**
