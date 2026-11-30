"""
Late-delivery risk prediction pipeline for Cargo 2000 air cargo shipments.
"""

from pathlib import Path
import sys
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CLEAN_PARQUET = PROJECT_ROOT / "data" / "processed" / "milestones_clean.parquet"
DEFAULT_SCORED_PARQUET = PROJECT_ROOT / "data" / "processed" / "scored_shipments.parquet"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "delivery_risk_model.joblib"

NUMERIC_FEATURE_CANDIDATES = [
    "legs",
    "i1_hops",
    "o_hops",
    "i1_rcs_delay",
    "i1_dep_1_delay",
    "i1_dep_2_delay",
    "i1_rcf_1_delay",
    "i1_rcf_2_delay",
    "i1_dlv_delay",
    "o_rcs_delay",
    "o_dep_1_delay",
    "o_dep_2_delay",
    "o_rcf_1_delay",
    "o_rcf_2_delay",
]

CATEGORICAL_FEATURE_CANDIDATES = [
    "i1_dep_1_place",
    "i1_rcf_1_place",
    "o_dep_1_place",
    "o_rcf_1_place",
]


def load_modeling_data(filepath: Optional[Path] = None) -> pd.DataFrame:
    """
    Load cleaned Cargo 2000 milestone data from Parquet.
    """
    path = Path(filepath) if filepath else DEFAULT_CLEAN_PARQUET
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned Parquet not found at '{path}'. Run Phase 3 preprocessing first."
        )
    return pd.read_parquet(path)


def build_features_and_target(
    df: pd.DataFrame,
    target_col: str = "o_dlv_delay",
    numeric_cols: Optional[list[str]] = None,
    categorical_cols: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """
    Build feature matrix X and binary late-delivery target y (1 where o_dlv_delay > 0).
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    valid_df = df[df[target_col].notna()].copy()
    y = (valid_df[target_col] > 0).astype(int)

    num_candidates = numeric_cols if numeric_cols is not None else NUMERIC_FEATURE_CANDIDATES
    cat_candidates = categorical_cols if categorical_cols is not None else CATEGORICAL_FEATURE_CANDIDATES

    selected_num = [c for c in num_candidates if c in valid_df.columns]
    selected_cat = [c for c in cat_candidates if c in valid_df.columns]

    if not selected_num and not selected_cat:
        raise ValueError("No valid feature columns found in DataFrame.")

    X = valid_df[selected_num + selected_cat].copy()
    for col in selected_num:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in selected_cat:
        X[col] = X[col].astype("string").fillna("MISSING")

    return X, y, selected_num, selected_cat


def _build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """
    Create preprocessing transformer with imputation, scaling, and one-hot encoding.
    """
    transformers = []

    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_delivery_risk_models(
    df: Optional[pd.DataFrame] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    model_path: Optional[Path] = None,
    save_model: bool = True,
) -> dict:
    """
    Train baseline Logistic Regression and HistGradientBoostingClassifier models,
    select the higher ROC-AUC model, and optionally persist to disk.
    """
    data = df if df is not None else load_modeling_data()
    X, y, num_cols, cat_cols = build_features_and_target(data)

    stratify_target = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    candidates = {
        "logistic_regression": Pipeline(
            steps=[
                ("prep", _build_preprocessor(num_cols, cat_cols)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("prep", _build_preprocessor(num_cols, cat_cols)),
                ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=random_state)),
            ]
        ),
    }

    metrics_rows = []
    fitted_models = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        row = {
            "model_name": name,
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        }
        metrics_rows.append(row)

    metrics_df = pd.DataFrame(metrics_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best_model_name = str(metrics_df.loc[0, "model_name"])
    best_pipeline = fitted_models[best_model_name]

    artifact = {
        "best_model_name": best_model_name,
        "pipeline": best_pipeline,
        "models": fitted_models,
        "metrics": metrics_df,
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
    }

    if save_model:
        target = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, target)

    return artifact


def load_trained_model(model_path: Optional[Path] = None) -> dict:
    """
    Load persisted delivery risk model artifact from disk.
    """
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at '{path}'. Run train_delivery_risk_models() first."
        )
    return joblib.load(path)


def score_delivery_risk(
    df: pd.DataFrame,
    artifact: Optional[dict] = None,
    model_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Score shipments with predicted late-delivery probability and operational risk tier.
    """
    bundle = artifact if artifact is not None else load_trained_model(model_path)
    pipeline = bundle["pipeline"]
    num_cols = bundle["numeric_cols"]
    cat_cols = bundle["categorical_cols"]

    scored = df.copy()
    for col in num_cols:
        if col not in scored.columns:
            scored[col] = np.nan
        scored[col] = pd.to_numeric(scored[col], errors="coerce")

    for col in cat_cols:
        if col not in scored.columns:
            scored[col] = "MISSING"
        scored[col] = scored[col].astype("string").fillna("MISSING")

    probs = pipeline.predict_proba(scored[num_cols + cat_cols])[:, 1]
    scored["late_delivery_risk_prob"] = np.round(probs, 4)
    scored["delivery_risk_tier"] = pd.cut(
        scored["late_delivery_risk_prob"],
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    ).astype(str)

    return scored


def _run_cli() -> None:
    """Train models on cleaned shipments, save joblib artifact, and refresh scored Parquet."""
    from src.model import (  # pylint: disable=import-outside-toplevel
        load_modeling_data as _load_data,
        score_delivery_risk as _score_df,
        train_delivery_risk_models as _train_models,
    )

    clean_df = _load_data(DEFAULT_CLEAN_PARQUET)
    artifact = _train_models(df=clean_df, save_model=True, model_path=DEFAULT_MODEL_PATH)
    scored_df = _score_df(clean_df, artifact=artifact)
    DEFAULT_SCORED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_parquet(DEFAULT_SCORED_PARQUET, index=False)

    print(f"Best model: {artifact['best_model_name']}")
    print(artifact["metrics"].to_string(index=False))
    print(f"Saved model artifact -> {DEFAULT_MODEL_PATH}")
    print(f"Saved scored shipments -> {DEFAULT_SCORED_PARQUET} ({len(scored_df)} rows)")


if __name__ == "__main__":
    _run_cli()
