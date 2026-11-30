"""
Air Cargo Station Performance & Dwell-Time Optimizer - Streamlit Dashboard.
"""

from pathlib import Path
import sys
import duckdb
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import score_delivery_risk  # noqa: E402


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "delivery_risk_model.joblib"
CLEAN_PARQUET = PROCESSED_DIR / "milestones_clean.parquet"
STAGE_KPIS_PARQUET = PROCESSED_DIR / "stage_kpis.parquet"
STATION_KPIS_PARQUET = PROCESSED_DIR / "station_kpis.parquet"
BOTTLENECK_PARQUET = PROCESSED_DIR / "bottleneck_stations.parquet"
SCORED_PARQUET = PROCESSED_DIR / "scored_shipments.parquet"

st.set_page_config(
    page_title="Air Cargo Station Performance & Dwell-Time Optimizer",
    page_icon="✈️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0e1117;
            color: #f0f2f6;
        }
        [data-testid="metric-container"] {
            background-color: #161b22;
            border: 1px solid #30363d;
            padding: 12px 16px;
            border-radius: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

COLUMN_GLOSSARY: dict[str, tuple[str, str]] = {
    "nr": ("Shipment ID", "Unique Cargo 2000 shipment identifier"),
    "legs": ("Legs", "Number of transport legs on the shipment (1 to 3)"),
    "i1_hops": ("Inbound Hops", "Flight hop count on incoming leg 1"),
    "o_hops": ("Outbound Hops", "Flight hop count on outgoing segment"),
    "i1_dep_1_place": ("DEP Station Code", "First incoming departure station code"),
    "i1_dep_1_delay": ("DEP Delay", "Delay offset at first departure (values above 0 are late)"),
    "o_dlv_delay": ("DLV Delay", "Delay offset at final delivery (values above 0 are late)"),
    "stage": ("Stage", "Cargo 2000 milestone stage code"),
    "sla_on_time_pct": ("On-Time SLA (%)", "Percentage of shipments meeting stage SLA"),
    "late_pct": ("Late Rate (%)", "Percentage of shipments late at the stage or station"),
    "shipment_count": ("Shipments", "Total shipment count in stage or station KPI table"),
    "shipments": ("Shipments", "Number of shipments handled at the station"),
    "station_code": ("Station Code", "Departure station identifier"),
    "late_dep_pct": ("Late DEP (%)", "Percentage of departures delayed past schedule"),
    "median_dep_delay": ("Median DEP Delay", "50th percentile departure delay (typical delay)"),
    "mean_dep_delay": ("Mean DEP Delay", "Average departure delay"),
    "p90_dep_delay": ("P90 DEP Delay", "90th percentile departure delay (high-delay tail)"),
    "late_dlv_pct": ("Late DLV (%)", "Percentage of final deliveries delayed past schedule"),
    "median_dlv_delay": ("Median DLV Delay", "50th percentile final delivery delay/slack"),
    "bottleneck_tier": ("Bottleneck Tier", "Priority tier: Critical, High Dwell / Tail Risk, or Monitor"),
    "severity_rank": ("Severity Rank", "1 = highest departure delay severity"),
    "bottleneck_rank": ("Bottleneck Rank", "Station bottleneck ranking"),
    "baseline_risk_prob": ("Baseline Risk", "Original predicted late-delivery probability"),
    "late_delivery_risk_prob": ("Simulated Risk Prob.", "Predicted late-delivery probability after dwell reduction"),
    "risk_prob_delta": ("Risk Delta", "Change in predicted probability vs. baseline"),
    "delivery_risk_tier": ("Risk Tier", "Low Risk, Medium Risk, or High Risk"),
}


def build_column_config(df: pd.DataFrame) -> dict:
    """Build Streamlit column_config labels and hover tooltips for columns present in df."""
    config = {}
    for col, (label, help_text) in COLUMN_GLOSSARY.items():
        if col in df.columns:
            config[col] = st.column_config.Column(label=label, help=help_text)
    return config


def render_table_guide() -> None:
    """Render an expandable glossary explaining raw Cargo 2000, KPI, bottleneck, and risk columns."""
    with st.expander("Table Header & Metric Guide"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                """
                **Shipment & Milestone Columns**
                - **Shipment ID (`nr`):** Unique Cargo 2000 shipment record number.
                - **Legs (`legs`) / Hops (`i1_hops`, `o_hops`):** Number of transport legs or intermediate flight hops.
                - **DEP Station Code (`i1_dep_1_place`):** First incoming departure station.
                - **DEP Delay (`i1_dep_1_delay`) / DLV Delay (`o_dlv_delay`):** Delay offset at departure or final delivery; values greater than `0` count as late.
                - **On-Time SLA (`sla_on_time_pct`) / Late Rate (`late_pct`, `late_dep_pct`, `late_dlv_pct`):** Share of shipments on time vs. late.
                """
            )
        with col_b:
            st.markdown(
                """
                **Delay Percentiles, Tiers & Risk Scores**
                - **Median DEP Delay (`median_dep_delay`):** 50th percentile departure delay; less skewed by extreme outliers than the mean.
                - **P90 DEP Delay (`p90_dep_delay`):** 90th percentile departure delay; highlights severe tail delays.
                - **Bottleneck Tier (`bottleneck_tier`) & Rank (`severity_rank`):** Station priority grouping (`1` = most severe departure bottleneck).
                - **Risk Prob. (`late_delivery_risk_prob`) & Risk Tier (`delivery_risk_tier`):** Model-predicted late-delivery probability and triage tier (`Low Risk`, `Medium Risk`, `High Risk`).
                """
            )


@st.cache_data
def load_dashboard_data() -> dict[str, pd.DataFrame]:
    """Load processed Cargo 2000 KPI, bottleneck, and risk-scored tables."""
    data: dict[str, pd.DataFrame] = {}
    for key, path in [
        ("clean", CLEAN_PARQUET),
        ("stage_kpis", STAGE_KPIS_PARQUET),
        ("station_kpis", STATION_KPIS_PARQUET),
        ("bottlenecks", BOTTLENECK_PARQUET),
        ("scored", SCORED_PARQUET),
    ]:
        if path.exists():
            data[key] = pd.read_parquet(path)
    return data


@st.cache_resource
def load_model_artifact() -> dict | None:
    """Load persisted late-delivery risk model artifact."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def _resolve_station_columns(df: pd.DataFrame) -> tuple[str, str, str]:
    """Return compatible (late_rate_col, volume_col, rank_col) for station tables."""
    late_col = "late_dep_pct" if "late_dep_pct" in df.columns else "late_pct"
    vol_col = "shipments" if "shipments" in df.columns else "shipment_count"
    rank_col = "severity_rank" if "severity_rank" in df.columns else "bottleneck_rank"
    return late_col, vol_col, rank_col


def query_filtered_shipments(
    df: pd.DataFrame,
    selected_legs: list[int],
    selected_stations: list[str],
    min_risk_prob: float,
) -> pd.DataFrame:
    """Filter shipment-level records via DuckDB SQL."""
    con = duckdb.connect(database=":memory:")
    con.register("shipments_tbl", df)

    conditions = ["1=1"]
    if selected_legs and "legs" in df.columns:
        legs_csv = ", ".join(str(int(x)) for x in selected_legs)
        conditions.append(f"CAST(legs AS INT) IN ({legs_csv})")

    if selected_stations and "i1_dep_1_place" in df.columns:
        escaped = ", ".join("'" + s.replace("'", "''") + "'" for s in selected_stations)
        conditions.append(f"CAST(i1_dep_1_place AS VARCHAR) IN ({escaped})")

    if "late_delivery_risk_prob" in df.columns:
        conditions.append(f"COALESCE(late_delivery_risk_prob, 0.0) >= {float(min_risk_prob)}")

    sql = f"""
    SELECT *
    FROM shipments_tbl
    WHERE {' AND '.join(conditions)}
    """
    filtered = con.execute(sql).df()
    con.close()
    return filtered


def simulate_dwell_reduction(
    df: pd.DataFrame,
    reduction_pct: int,
    artifact: dict | None,
    scope: str = "All Filtered Shipments",
) -> pd.DataFrame:
    """Scale positive departure delays down and re-score late-delivery risk probabilities."""
    sim_df = df.copy()
    if sim_df.empty:
        return sim_df

    if "late_delivery_risk_prob" in sim_df.columns:
        sim_df["baseline_risk_prob"] = sim_df["late_delivery_risk_prob"]

    if reduction_pct <= 0 or artifact is None:
        if "baseline_risk_prob" in sim_df.columns:
            sim_df["risk_prob_delta"] = 0.0
        return sim_df

    factor = 1.0 - (reduction_pct / 100.0)
    dep_delay_cols = [c for c in sim_df.columns if "_dep_" in c and c.endswith("_delay")]

    if scope == "High-Risk Shipments Only" and "delivery_risk_tier" in sim_df.columns:
        target_mask = sim_df["delivery_risk_tier"] == "High Risk"
    else:
        target_mask = pd.Series(True, index=sim_df.index)

    for col in dep_delay_cols:
        pos_mask = target_mask & (sim_df[col] > 0)
        sim_df.loc[pos_mask, col] = sim_df.loc[pos_mask, col] * factor
        on_time_col = col.replace("_delay", "_on_time")
        if on_time_col in sim_df.columns:
            sim_df[on_time_col] = (sim_df[col] <= 0).astype(int)

    drop_existing = [c for c in ["late_delivery_risk_prob", "delivery_risk_tier"] if c in sim_df.columns]
    scored_sim = score_delivery_risk(sim_df.drop(columns=drop_existing), artifact=artifact)

    if "baseline_risk_prob" in scored_sim.columns and "late_delivery_risk_prob" in scored_sim.columns:
        scored_sim["risk_prob_delta"] = (
            scored_sim["late_delivery_risk_prob"] - scored_sim["baseline_risk_prob"]
        )

    return scored_sim


data = load_dashboard_data()
artifact = load_model_artifact()

if not data:
    st.error("Processed Parquet files not found under data/processed/. Run notebooks 02 through 05 first.")
    st.stop()

st.title("Air Cargo Station Performance & Dwell-Time Optimizer")
st.caption("Cargo 2000 Milestone Telemetry | Stage SLA Compliance, Station Bottlenecks & Late-Delivery Risk")

render_table_guide()

# Sidebar filters & what-if dwell simulator
st.sidebar.header("Operational Filters")
base_shipments = data.get("scored", data.get("clean", pd.DataFrame()))

available_legs = (
    sorted(base_shipments["legs"].dropna().astype(int).unique().tolist())
    if not base_shipments.empty and "legs" in base_shipments.columns
    else []
)
selected_legs = st.sidebar.multiselect("Shipment Legs", options=available_legs, default=available_legs)

available_stations = (
    sorted(base_shipments["i1_dep_1_place"].dropna().astype(str).unique().tolist())
    if not base_shipments.empty and "i1_dep_1_place" in base_shipments.columns
    else []
)
selected_stations = st.sidebar.multiselect(
    "Departure Station (i1_dep_1_place)",
    options=available_stations,
    default=[],
)

min_risk_prob = st.sidebar.slider(
    "Minimum Baseline Risk Probability",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.05,
)

st.sidebar.divider()
st.sidebar.header("What-If Dwell Simulator")
dwell_reduction_pct = st.sidebar.slider(
    "Departure Dwell Reduction (%)",
    min_value=0,
    max_value=60,
    value=0,
    step=5,
    help="Reduces positive departure delays across selected shipments and re-runs the risk classifier.",
)
sim_scope = st.sidebar.radio(
    "Simulation Target Scope",
    options=["All Filtered Shipments", "High-Risk Shipments Only"],
    index=0,
)

if dwell_reduction_pct > 0 and artifact is None:
    st.sidebar.warning("models/delivery_risk_model.joblib not found; run Notebook 05 to enable live re-scoring.")

filtered_df = (
    query_filtered_shipments(base_shipments, selected_legs, selected_stations, min_risk_prob)
    if not base_shipments.empty
    else pd.DataFrame()
)

baseline_high_risk = (
    int((filtered_df["delivery_risk_tier"] == "High Risk").sum())
    if not filtered_df.empty and "delivery_risk_tier" in filtered_df.columns
    else 0
)

simulated_df = simulate_dwell_reduction(
    filtered_df,
    reduction_pct=dwell_reduction_pct,
    artifact=artifact,
    scope=sim_scope,
)

# Top KPI row
col1, col2, col3, col4 = st.columns(4)
total_shipments = len(simulated_df) if not simulated_df.empty else len(base_shipments)
late_dlv_rate = (
    (simulated_df["o_dlv_delay"] > 0).mean() * 100
    if not simulated_df.empty and "o_dlv_delay" in simulated_df.columns
    else 0.0
)
late_dep_rate = (
    (simulated_df["i1_dep_1_delay"] > 0).mean() * 100
    if not simulated_df.empty and "i1_dep_1_delay" in simulated_df.columns
    else 0.0
)
sim_high_risk = (
    int((simulated_df["delivery_risk_tier"] == "High Risk").sum())
    if not simulated_df.empty and "delivery_risk_tier" in simulated_df.columns
    else 0
)
high_risk_delta = sim_high_risk - baseline_high_risk

col1.metric("Filtered Shipments", f"{total_shipments:,}")
col2.metric("Late Departure Rate (i1_dep_1)", f"{late_dep_rate:.1f}%")
col3.metric("Late Delivery Rate (o_dlv)", f"{late_dlv_rate:.1f}%")
col4.metric(
    "High-Risk Shipments",
    f"{sim_high_risk:,}",
    delta=f"{high_risk_delta:+,} vs baseline" if dwell_reduction_pct > 0 else None,
    delta_color="inverse",
)

tab1, tab2, tab3 = st.tabs(["Stage SLA & Bottlenecks", "Station Priority Matrix", "Shipment Risk Queue"])

with tab1:
    st.subheader("Milestone Stage On-Time SLA & Delay Profile")
    if "stage_kpis" in data and not data["stage_kpis"].empty:
        stage_df = data["stage_kpis"].sort_values("sla_on_time_pct", ascending=True)
        fig_stage = px.bar(
            stage_df,
            x="sla_on_time_pct",
            y="stage",
            orientation="h",
            color="late_pct",
            color_continuous_scale="RdYlGn_r",
            labels={"sla_on_time_pct": "On-Time SLA (%)", "stage": "Milestone Stage", "late_pct": "Late (%)"},
            title="On-Time SLA Compliance Across Core Cargo 2000 Stages",
        )
        fig_stage.update_layout(template="plotly_dark", height=420)
        st.plotly_chart(fig_stage, use_container_width=True)
        st.dataframe(
            data["stage_kpis"],
            column_config=build_column_config(data["stage_kpis"]),
            use_container_width=True,
        )

with tab2:
    st.subheader("Station Bottleneck Tiers & Departure Dwell Severity")
    source_choice = (
        st.radio(
            "Station Table Source",
            options=[
                k
                for k in ("bottlenecks", "station_kpis")
                if k in data and not data[k].empty
            ],
            format_func=lambda k: (
                "Bottleneck Tiers (bottleneck_stations.parquet)"
                if k == "bottlenecks"
                else "Station KPIs (station_kpis.parquet)"
            ),
            horizontal=True,
        )
        if (("bottlenecks" in data and not data["bottlenecks"].empty) or ("station_kpis" in data and not data["station_kpis"].empty))
        else None
    )

    bn_df = data.get(source_choice, pd.DataFrame()) if source_choice else pd.DataFrame()
    if not bn_df.empty:
        if selected_stations and "station_code" in bn_df.columns:
            bn_view = bn_df[bn_df["station_code"].astype(str).isin(selected_stations)].copy()
        else:
            bn_view = bn_df.copy()

        if not bn_view.empty:
            late_col, vol_col, rank_col = _resolve_station_columns(bn_view)
            color_col = "bottleneck_tier" if "bottleneck_tier" in bn_view.columns else None

            if "bottleneck_tier" in bn_view.columns:
                tier_options = sorted(bn_view["bottleneck_tier"].dropna().astype(str).unique().tolist())
                selected_tiers = st.multiselect("Filter Bottleneck Tier", options=tier_options, default=tier_options)
                if selected_tiers:
                    bn_view = bn_view[bn_view["bottleneck_tier"].astype(str).isin(selected_tiers)]

            scatter_kwargs = {
                "data_frame": bn_view,
                "x": "median_dep_delay",
                "y": late_col,
                "color": color_col,
                "hover_name": "station_code" if "station_code" in bn_view.columns else None,
                "labels": {
                    "median_dep_delay": "Median Departure Delay",
                    late_col: "Late Departure Rate (%)",
                    vol_col: "Shipments",
                },
                "title": "Station Departure Delay vs. Late Rate by Volume",
            }
            if vol_col in bn_view.columns:
                scatter_kwargs["size"] = vol_col

            fig_station = px.scatter(**scatter_kwargs)
            fig_station.update_layout(template="plotly_dark", height=440)
            st.plotly_chart(fig_station, use_container_width=True)

            if rank_col in bn_view.columns:
                bn_view = bn_view.sort_values(rank_col, ascending=True)
            st_table = bn_view.head(25)
            st.dataframe(
                st_table,
                column_config=build_column_config(st_table),
                use_container_width=True,
            )
        else:
            st.info("No station records match the current filter selection.")

with tab3:
    st.subheader("Scored Shipment Risk Queue & Dwell-Reduction Impact")
    if not simulated_df.empty:
        if dwell_reduction_pct > 0 and "baseline_risk_prob" in simulated_df.columns:
            avg_base = simulated_df["baseline_risk_prob"].mean() * 100
            avg_sim = simulated_df["late_delivery_risk_prob"].mean() * 100
            st.info(
                f"Simulating a **{dwell_reduction_pct}%** departure dwell reduction ({sim_scope}): "
                f"average late-delivery risk drops from **{avg_base:.1f}%** to **{avg_sim:.1f}%**, "
                f"and High-Risk shipments change from **{baseline_high_risk:,}** to **{sim_high_risk:,}** ({high_risk_delta:+,})."
            )

        if "delivery_risk_tier" in simulated_df.columns:
            tier_counts = simulated_df["delivery_risk_tier"].value_counts().reset_index()
            tier_counts.columns = ["delivery_risk_tier", "shipments"]
            fig_tier = px.bar(
                tier_counts,
                x="delivery_risk_tier",
                y="shipments",
                color="delivery_risk_tier",
                title="Shipments by Predicted Late-Delivery Risk Tier",
            )
            fig_tier.update_layout(template="plotly_dark", height=360)
            st.plotly_chart(fig_tier, use_container_width=True)

        candidate_cols = [
            "nr",
            "legs",
            "i1_hops",
            "o_hops",
            "i1_dep_1_place",
            "i1_dep_1_delay",
            "o_dlv_delay",
        ]
        if dwell_reduction_pct > 0 and "baseline_risk_prob" in simulated_df.columns:
            candidate_cols.extend(["baseline_risk_prob", "late_delivery_risk_prob", "risk_prob_delta", "delivery_risk_tier"])
        else:
            candidate_cols.extend(["late_delivery_risk_prob", "delivery_risk_tier"])

        display_cols = [c for c in candidate_cols if c in simulated_df.columns]
        sort_col = "late_delivery_risk_prob" if "late_delivery_risk_prob" in display_cols else display_cols[0]
        queue_table = simulated_df.sort_values(sort_col, ascending=False)[display_cols].head(100)
        st.dataframe(
            queue_table,
            column_config=build_column_config(queue_table),
            use_container_width=True,
        )

st.divider()
st.caption("Developed by Aklilu Abera Dana | Supply Chain Data Analyst")