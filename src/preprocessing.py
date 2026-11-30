"""
Cleaning and feature engineering utilities for Cargo 2000 milestone records.
"""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_PARQUET = PROJECT_ROOT / "data" / "processed" / "milestones_clean.parquet"


def replace_question_marks_and_cast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace literal '?' missing markers with NaN and cast numeric-like columns to float64.
    """
    out = df.replace("?", np.nan).copy()
    out.columns = [str(col).strip().lower().replace(" ", "_") for col in out.columns]

    for col in out.columns:
        non_null = out[col].dropna()
        if non_null.empty:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            continue

        numeric_series = pd.to_numeric(out[col], errors="coerce")
        if numeric_series.notna().sum() >= int(non_null.shape[0] * 0.9):
            out[col] = numeric_series

    return out


def drop_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where all values are NaN, or where core shipment/leg fields are all missing.
    """
    cleaned = df.dropna(how="all").copy()

    core_check_cols = [
        c for c in ["nr", "legs", "i1_rcs_p", "i1_rcs_e", "o_rcs_p", "o_rcs_e"]
        if c in cleaned.columns
    ]
    if core_check_cols:
        cleaned = cleaned.dropna(subset=core_check_cols, how="all").copy()

    return cleaned.reset_index(drop=True)


def add_delay_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute planned-vs-actual variance (effective minus planned) for matching *_p and *_e pairs,
    plus primary incoming leg 1 delay and total end-to-end delivery variance features.
    """
    out = df.copy()
    p_cols = {col[:-2]: col for col in out.columns if col.endswith("_p")}
    e_cols = {col[:-2]: col for col in out.columns if col.endswith("_e")}

    common_bases = sorted(set(p_cols).intersection(e_cols))
    for base in common_bases:
        p_col = p_cols[base]
        e_col = e_cols[base]
        delay_col = f"{base}_delay"
        out[delay_col] = out[e_col] - out[p_col]
        out[f"{base}_on_time"] = (out[delay_col] <= 0).where(out[delay_col].notna())

    # Primary bottleneck & end-to-end summary helpers
    if {"i1_dep_1_e", "i1_dep_1_p"}.issubset(out.columns):
        out["i1_dep_1_delay"] = out["i1_dep_1_e"] - out["i1_dep_1_p"]
        out["i1_dep_1_is_late"] = (out["i1_dep_1_delay"] > 0).where(out["i1_dep_1_delay"].notna())

    if {"o_dlv_e", "o_dlv_p"}.issubset(out.columns):
        out["o_dlv_delay"] = out["o_dlv_e"] - out["o_dlv_p"]

    return out


def preprocess_milestones(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
    save_parquet: bool = True,
) -> pd.DataFrame:
    """
    Run full cleaning and delay feature engineering pipeline and optionally save to Parquet.
    """
    cleaned = replace_question_marks_and_cast_numeric(df)
    cleaned = drop_empty_rows(cleaned)
    featured = add_delay_features(cleaned)

    if save_parquet:
        target = Path(output_path) if output_path else DEFAULT_PROCESSED_PARQUET
        target.parent.mkdir(parents=True, exist_ok=True)
        featured.to_parquet(target, index=False)

    return featured