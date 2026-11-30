"""
Bottleneck diagnostics by leg count, hop count, and station codes for Cargo 2000 milestones.
"""

from pathlib import Path
from typing import Optional
import duckdb
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLEAN_PARQUET = PROJECT_ROOT / "data" / "processed" / "milestones_clean.parquet"


def load_clean_data(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Load cleaned Cargo 2000 milestone dataset from Parquet.
    """
    path = Path(filepath) if filepath else DEFAULT_CLEAN_PARQUET
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{path}'. Run Phase 3 preprocessing first."
        )
    return pd.read_parquet(path)


def analyze_bottlenecks_by_legs(
    df: pd.DataFrame,
    leg_col: str = "legs",
    dep_delay_col: str = "i1_dep_1_delay",
    dlv_delay_col: str = "o_dlv_delay",
) -> pd.DataFrame:
    """
    Compare departure and delivery delay distributions and late-shipment rates by shipment leg count.
    """
    if leg_col not in df.columns or dep_delay_col not in df.columns:
        raise KeyError(f"Missing required columns '{leg_col}' or '{dep_delay_col}'.")

    has_dlv = dlv_delay_col in df.columns
    dlv_median_expr = f"ROUND(MEDIAN({dlv_delay_col}), 2)" if has_dlv else "CAST(NULL AS DOUBLE)"
    dlv_p90_expr = f"ROUND(QUANTILE_CONT({dlv_delay_col}, 0.90), 2)" if has_dlv else "CAST(NULL AS DOUBLE)"
    dlv_late_expr = (
        f"ROUND(AVG(CASE WHEN {dlv_delay_col} > 0 THEN 100.0 ELSE 0.0 END), 2)"
        if has_dlv
        else "CAST(NULL AS DOUBLE)"
    )

    query = f"""
    SELECT
        CAST({leg_col} AS INT) AS leg_count,
        COUNT(*) AS shipments,
        ROUND(AVG(CASE WHEN {dep_delay_col} > 0 THEN 100.0 ELSE 0.0 END), 2) AS late_dep_pct,
        ROUND(MEDIAN({dep_delay_col}), 2) AS median_dep_delay,
        ROUND(AVG({dep_delay_col}), 2) AS mean_dep_delay,
        ROUND(QUANTILE_CONT({dep_delay_col}, 0.90), 2) AS p90_dep_delay,
        {dlv_late_expr} AS late_dlv_pct,
        {dlv_median_expr} AS median_dlv_delay,
        {dlv_p90_expr} AS p90_dlv_delay
    FROM clean_tbl
    WHERE {leg_col} IS NOT NULL
      AND {dep_delay_col} IS NOT NULL
    GROUP BY {leg_col}
    ORDER BY leg_count ASC
    """

    con = duckdb.connect(database=":memory:")
    con.register("clean_tbl", df)
    result = con.execute(query).df()
    con.close()
    return result


def analyze_bottlenecks_by_hops(
    df: pd.DataFrame,
    hop_col: str = "i1_hops",
    dep_delay_col: str = "i1_dep_1_delay",
    dlv_delay_col: str = "o_dlv_delay",
    min_shipments: int = 5,
) -> pd.DataFrame:
    """
    Diagnose how flight hop count on a leg affects departure and final delivery delays.
    """
    if hop_col not in df.columns or dep_delay_col not in df.columns:
        raise KeyError(f"Missing required columns '{hop_col}' or '{dep_delay_col}'.")

    has_dlv = dlv_delay_col in df.columns
    dlv_median_expr = f"ROUND(MEDIAN({dlv_delay_col}), 2)" if has_dlv else "CAST(NULL AS DOUBLE)"
    dlv_p90_expr = f"ROUND(QUANTILE_CONT({dlv_delay_col}, 0.90), 2)" if has_dlv else "CAST(NULL AS DOUBLE)"
    dlv_late_expr = (
        f"ROUND(AVG(CASE WHEN {dlv_delay_col} > 0 THEN 100.0 ELSE 0.0 END), 2)"
        if has_dlv
        else "CAST(NULL AS DOUBLE)"
    )

    query = f"""
    SELECT
        '{hop_col}' AS hop_dimension,
        CAST({hop_col} AS INT) AS hop_count,
        COUNT(*) AS shipments,
        ROUND(AVG(CASE WHEN {dep_delay_col} > 0 THEN 100.0 ELSE 0.0 END), 2) AS late_dep_pct,
        ROUND(MEDIAN({dep_delay_col}), 2) AS median_dep_delay,
        ROUND(AVG({dep_delay_col}), 2) AS mean_dep_delay,
        ROUND(QUANTILE_CONT({dep_delay_col}, 0.90), 2) AS p90_dep_delay,
        {dlv_late_expr} AS late_dlv_pct,
        {dlv_median_expr} AS median_dlv_delay,
        {dlv_p90_expr} AS p90_dlv_delay
    FROM clean_tbl
    WHERE {hop_col} IS NOT NULL
      AND {dep_delay_col} IS NOT NULL
    GROUP BY {hop_col}
    HAVING COUNT(*) >= {int(min_shipments)}
    ORDER BY hop_count ASC
    """

    con = duckdb.connect(database=":memory:")
    con.register("clean_tbl", df)
    result = con.execute(query).df()
    con.close()
    return result


def diagnose_station_bottlenecks(
    df: pd.DataFrame,
    station_col: str = "i1_dep_1_place",
    dep_delay_col: str = "i1_dep_1_delay",
    dlv_delay_col: str = "o_dlv_delay",
    min_shipments: int = 10,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Rank stations by departure and delivery bottleneck severity and assign actionable priority tiers.
    """
    if station_col not in df.columns or dep_delay_col not in df.columns:
        raise KeyError(f"Missing required columns '{station_col}' or '{dep_delay_col}'.")

    has_dlv = dlv_delay_col in df.columns
    dlv_median_expr = f"ROUND(MEDIAN({dlv_delay_col}), 2)" if has_dlv else "CAST(NULL AS DOUBLE)"
    dlv_late_expr = (
        f"ROUND(AVG(CASE WHEN {dlv_delay_col} > 0 THEN 100.0 ELSE 0.0 END), 2)"
        if has_dlv
        else "CAST(NULL AS DOUBLE)"
    )

    query = f"""
    WITH station_stats AS (
        SELECT
            '{station_col}' AS station_role,
            CAST({station_col} AS BIGINT) AS station_code,
            COUNT(*) AS shipments,
            ROUND(AVG(CASE WHEN {dep_delay_col} > 0 THEN 100.0 ELSE 0.0 END), 2) AS late_dep_pct,
            ROUND(MEDIAN({dep_delay_col}), 2) AS median_dep_delay,
            ROUND(AVG({dep_delay_col}), 2) AS mean_dep_delay,
            ROUND(QUANTILE_CONT({dep_delay_col}, 0.90), 2) AS p90_dep_delay,
            {dlv_late_expr} AS late_dlv_pct,
            {dlv_median_expr} AS median_dlv_delay
        FROM clean_tbl
        WHERE {station_col} IS NOT NULL
          AND {dep_delay_col} IS NOT NULL
        GROUP BY {station_col}
        HAVING COUNT(*) >= {int(min_shipments)}
    )
    SELECT
        *,
        CASE
            WHEN median_dep_delay >= 500.0 AND late_dep_pct >= 85.0 THEN 'Critical Departure Bottleneck'
            WHEN median_dep_delay >= 250.0 OR late_dlv_pct >= 35.0 THEN 'High Dwell / Tail Risk'
            ELSE 'Monitor / Standard'
        END AS bottleneck_tier,
        DENSE_RANK() OVER (ORDER BY median_dep_delay DESC, late_dep_pct DESC) AS severity_rank
    FROM station_stats
    ORDER BY severity_rank ASC, shipments DESC
    LIMIT {int(top_n)}
    """

    con = duckdb.connect(database=":memory:")
    con.register("clean_tbl", df)
    result = con.execute(query).df()
    con.close()
    return result


def build_bottleneck_report(
    df: Optional[pd.DataFrame] = None,
    min_shipments: int = 10,
    top_n: int = 15,
) -> dict[str, pd.DataFrame]:
    """
    Generate a combined diagnostic dictionary covering legs, incoming/outgoing hops, and stations.
    """
    data = df if df is not None else load_clean_data()
    report: dict[str, pd.DataFrame] = {
        "by_legs": analyze_bottlenecks_by_legs(data),
        "by_i1_hops": analyze_bottlenecks_by_hops(
            data, hop_col="i1_hops", min_shipments=min(min_shipments, 5)
        ),
        "by_stations": diagnose_station_bottlenecks(
            data,
            station_col="i1_dep_1_place",
            dep_delay_col="i1_dep_1_delay",
            dlv_delay_col="o_dlv_delay",
            min_shipments=min_shipments,
            top_n=top_n,
        ),
    }

    if "o_hops" in data.columns and "o_dep_1_delay" in data.columns:
        report["by_o_hops"] = analyze_bottlenecks_by_hops(
            data,
            hop_col="o_hops",
            dep_delay_col="o_dep_1_delay",
            dlv_delay_col="o_dlv_delay",
            min_shipments=min(min_shipments, 5),
        )

    return report