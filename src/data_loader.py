"""
Data loading and initial schema inspection for Cargo 2000 milestone records.
"""

from pathlib import Path
from typing import Optional
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_CSV = PROJECT_ROOT / "data" / "raw" / "cargo2000_milestones.csv"


def load_raw_milestones(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Load raw Cargo 2000 CSV from data/raw/cargo2000_milestones.csv and normalize headers.
    """
    target_path = Path(filepath) if filepath else DEFAULT_RAW_CSV
    if not target_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {target_path}")

    df = pd.read_csv(target_path, low_memory=False)
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
    return df


def quick_audit(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a compact column-level summary of dtype, non-null count, missing %, and unique values.
    """
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "non_null": df.notna().sum().values,
        "missing_pct": (df.isna().mean() * 100).round(2).values,
        "unique_vals": df.nunique(dropna=True).values,
    }, index=df.columns)