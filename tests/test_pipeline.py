"""
Unit tests for Cargo 2000 KPI, bottleneck analysis, and risk modeling modules.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import analysis, kpi_calculator, model  # noqa: E402


@pytest.fixture
def sample_cargo_df() -> pd.DataFrame:
    """Create a synthetic Cargo 2000 shipment DataFrame with realistic delay/SLA fields."""
    rng = np.random.default_rng(42)
    n = 120
    stations = ["671", "456", "349", "527", "809"]

    dep_delay = rng.normal(loc=240.0, scale=180.0, size=n)
    dep_delay[:25] = rng.uniform(-60.0, 0.0, size=25)
    dep_delay[25:55] = rng.uniform(350.0, 950.0, size=30)

    dlv_delay = 0.65 * dep_delay + rng.normal(loc=-400.0, scale=900.0, size=n)
    dlv_delay[25:55] += 1800.0

    df = pd.DataFrame(
        {
            "nr": np.arange(1, n + 1),
            "legs": rng.choice([1, 2, 3], size=n, p=[0.5, 0.35, 0.15]),
            "i1_hops": rng.choice([1, 2], size=n, p=[0.7, 0.3]),
            "o_hops": rng.choice([1, 2], size=n, p=[0.75, 0.25]),
            "i1_dep_1_place": rng.choice(stations, size=n),
            "i1_rcf_1_place": rng.choice(["101", "202", "303"], size=n),
            "o_dep_1_place": rng.choice(["404", "505"], size=n),
            "o_rcf_1_place": rng.choice(["606", "707"], size=n),
            "i1_dep_1_delay": dep_delay,
            "i1_rcf_1_delay": dep_delay * 0.9 + rng.normal(0, 50, size=n),
            "o_dep_1_delay": dep_delay * 1.1 + rng.normal(0, 60, size=n),
            "o_dlv_delay": dlv_delay,
        }
    )

    for col in [
        "i1_dep_1_on_time",
        "i1_rcf_1_on_time",
        "o_dep_1_on_time",
        "o_dlv_on_time",
    ]:
        delay_col = col.replace("_on_time", "_delay")
        if delay_col in df.columns:
            df[col] = (df[delay_col] <= 0).astype(int)

    return df


def _find_callable(module, candidates: list[str]):
    """Return the first callable matching any candidate name in module."""
    for name in candidates:
        attr = getattr(module, name, None)
        if callable(attr):
            return attr
    return None


def test_kpi_calculator_stage_and_station_outputs(sample_cargo_df: pd.DataFrame):
    """Verify stage and station KPI functions return non-empty DataFrames with valid rates."""
    stage_fn = _find_callable(
        kpi_calculator,
        ["compute_stage_kpis", "calculate_stage_kpis", "build_stage_kpis", "get_stage_kpis"],
    )
    station_fn = _find_callable(
        kpi_calculator,
        ["compute_station_kpis", "calculate_station_kpis", "build_station_kpis", "get_station_kpis"],
    )

    assert stage_fn is not None, "No stage KPI function found in src/kpi_calculator.py"
    assert station_fn is not None, "No station KPI function found in src/kpi_calculator.py"

    stage_kpis = stage_fn(sample_cargo_df)
    assert isinstance(stage_kpis, pd.DataFrame)
    assert not stage_kpis.empty
    if "sla_on_time_pct" in stage_kpis.columns:
        assert stage_kpis["sla_on_time_pct"].between(0.0, 100.0).all()

    try:
        station_kpis = station_fn(sample_cargo_df, min_shipments=10)
    except TypeError:
        station_kpis = station_fn(sample_cargo_df)

    assert isinstance(station_kpis, pd.DataFrame)
    assert not station_kpis.empty
    for vol_col in ("shipments", "shipment_count"):
        if vol_col in station_kpis.columns:
            assert (station_kpis[vol_col] >= 10).all()


def test_analysis_bottlenecks_and_segmentation(sample_cargo_df: pd.DataFrame):
    """Verify station bottleneck diagnosis and leg/hop breakdowns produce valid tiers."""
    bottleneck_fn = _find_callable(
        analysis,
        [
            "diagnose_station_bottlenecks",
            "analyze_station_bottlenecks",
            "classify_station_bottlenecks",
            "get_bottleneck_stations",
        ],
    )
    assert bottleneck_fn is not None, "No station bottleneck function found in src/analysis.py"

    try:
        bn_df = bottleneck_fn(sample_cargo_df, min_shipments=10)
    except TypeError:
        bn_df = bottleneck_fn(sample_cargo_df)

    assert isinstance(bn_df, pd.DataFrame)
    assert not bn_df.empty
    if "bottleneck_tier" in bn_df.columns:
        assert bn_df["bottleneck_tier"].notna().all()
    if "late_dep_pct" in bn_df.columns:
        assert bn_df["late_dep_pct"].between(0.0, 100.0).all()


def test_model_training_and_scoring_pipeline(sample_cargo_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Verify feature building, model training, and risk scoring without touching repo artifacts."""
    monkeypatch.setattr(model, "PROJECT_ROOT", tmp_path)

    build_fn = _find_callable(model, ["build_features_and_target", "prepare_features_and_target"])
    train_fn = _find_callable(model, ["train_delivery_risk_models", "train_risk_models"])
    score_fn = _find_callable(model, ["score_delivery_risk", "predict_delivery_risk"])

    assert build_fn is not None, "build_features_and_target not found in src/model.py"
    assert train_fn is not None, "train_delivery_risk_models not found in src/model.py"
    assert score_fn is not None, "score_delivery_risk not found in src/model.py"

    X, y, num_cols, cat_cols = build_fn(sample_cargo_df)
    assert len(X) == len(sample_cargo_df)
    assert len(y) == len(sample_cargo_df)
    assert set(np.unique(y)).issubset({0, 1})
    assert len(num_cols) > 0
    assert len(cat_cols) > 0

    try:
        artifact = train_fn(sample_cargo_df, test_size=0.25, random_state=42, save_model=False)
    except TypeError:
        artifact = train_fn(sample_cargo_df)

    assert isinstance(artifact, dict)
    assert "best_model_name" in artifact

    scored = score_fn(sample_cargo_df, artifact=artifact)
    assert isinstance(scored, pd.DataFrame)
    assert len(scored) == len(sample_cargo_df)
    if "late_delivery_risk_prob" in scored.columns:
        probs = scored["late_delivery_risk_prob"].dropna()
        assert (probs >= 0.0).all() and (probs <= 1.0).all()
    if "delivery_risk_tier" in scored.columns:
        assert scored["delivery_risk_tier"].notna().all()