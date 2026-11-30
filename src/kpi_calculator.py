"""
KPI calculation and station performance aggregation using DuckDB and Pandas.
"""

from pathlib import Path
from typing import Optional
import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLEAN_PARQUET = PROJECT_ROOT / "data" / "processed" / "milestones_clean.parquet"
DEFAULT_STATION_KPIS_PARQUET = PROJECT_ROOT / "data" / "processed" / "station_kpis.parquet"


def load_clean_milestones(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Load cleaned milestones Parquet file from data/processed/milestones_clean.parquet.
    """
    path = Path(filepath) if filepath else DEFAULT_CLEAN_PARQUET
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned Parquet not found at '{path}'. Run Phase 3 preprocessing first."
        )
    return pd.read_parquet(path)


def compute_overall_stage_kpis(df: pd.DataFrame, sla_threshold: float = 0.0) -> pd.DataFrame:
    """
    Use DuckDB SQL to compute milestone delay and on-time SLA metrics across core stages.
    """
    stage_specs = [
        ("i1_rcs", "i1_rcs_delay"),
        ("i1_dep_1", "i1_dep_1_delay"),
        ("i1_rcf_1", "i1_rcf_1_delay"),
        ("i1_dlv", "i1_dlv_delay"),
        ("o_rcs", "o_rcs_delay"),
        ("o_dep_1", "o_dep_1_delay"),
        ("o_rcf_1", "o_rcf_1_delay"),
        ("o_dlv", "o_dlv_delay"),
    ]

    con = duckdb.connect(database=":memory:")
    con.register("milestones_tbl", df)

    rows = []
    for stage_name, col_name in stage_specs:
        if col_name not in df.columns:
            continue

        query = f"""
        SELECT
            '{stage_name}' AS stage,
            '{col_name}' AS metric_col,
            COUNT({col_name}) AS valid_shipments,
            ROUND(AVG(CASE WHEN {col_name} <= {sla_threshold} THEN 100.0 ELSE 0.0 END), 2) AS sla_on_time_pct,
            ROUND(AVG(CASE WHEN {col_name} > {sla_threshold} THEN 100.0 ELSE 0.0 END), 2) AS late_pct,
            ROUND(MEDIAN({col_name}), 2) AS median_delay,
            ROUND(AVG({col_name}), 2) AS mean_delay,
            ROUND(QUANTILE_CONT({col_name}, 0.90), 2) AS p90_delay,
            ROUND(MAX({col_name}), 2) AS max_delay
        FROM milestones_tbl
        WHERE {col_name} IS NOT NULL
        """
        res = con.execute(query).df()
        rows.append(res)

    con.close()
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def compute_station_kpis(
    df: pd.DataFrame,
    station_col: str = "i1_dep_1_place",
    delay_col: str = "i1_dep_1_delay",
    dlv_delay_col: str = "o_dlv_delay",
    sla_threshold: float = 0.0,
    min_shipments: int = 10,
    output_path: Optional[Path] = None,
    save_parquet: bool = True,
) -> pd.DataFrame:
    """
    Aggregate station-level performance KPIs via DuckDB SQL and optionally save to Parquet.
    """
    if station_col not in df.columns or delay_col not in df.columns:
        raise KeyError(f"Required columns '{station_col}' or '{delay_col}' missing from DataFrame.")

    has_dlv = dlv_delay_col in df.columns
    dlv_median_expr = f"ROUND(MEDIAN({dlv_delay_col}), 2)" if has_dlv else "CAST(NULL AS DOUBLE)"
    dlv_mean_expr = f"ROUND(AVG({dlv_delay_col}), 2)" if has_dlv else "CAST(NULL AS DOUBLE)"

    query = f"""
    WITH station_agg AS (
        SELECT
            CAST({station_col} AS BIGINT) AS station_code,
            COUNT(*) AS shipment_count,
            ROUND(AVG(CASE WHEN {delay_col} <= {sla_threshold} THEN 100.0 ELSE 0.0 END), 2) AS on_time_sla_pct,
            ROUND(AVG(CASE WHEN {delay_col} > {sla_threshold} THEN 100.0 ELSE 0.0 END), 2) AS late_pct,
            ROUND(MEDIAN({delay_col}), 2) AS median_dep_delay,
            ROUND(AVG({delay_col}), 2) AS mean_dep_delay,
            ROUND(QUANTILE_CONT({delay_col}, 0.90), 2) AS p90_dep_delay,
            {dlv_median_expr} AS median_dlv_delay,
            {dlv_mean_expr} AS mean_dlv_delay
        FROM milestones_tbl
        WHERE {station_col} IS NOT NULL
          AND {delay_col} IS NOT NULL
        GROUP BY {station_col}
        HAVING COUNT(*) >= {int(min_shipments)}
    )
    SELECT
        *,
        DENSE_RANK() OVER (ORDER BY median_dep_delay DESC, late_pct DESC) AS bottleneck_rank
    FROM station_agg
    ORDER BY bottleneck_rank ASC, shipment_count DESC
    """

    con = duckdb.connect(database=":memory:")
    con.register("milestones_tbl", df)
    station_kpis = con.execute(query).df()
    con.close()

    if save_parquet:
        target = Path(output_path) if output_path else DEFAULT_STATION_KPIS_PARQUET
        target.parent.mkdir(parents=True, exist_ok=True)
        station_kpis.to_parquet(target, index=False)

    return station_kpis