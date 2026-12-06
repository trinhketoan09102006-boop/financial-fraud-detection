
"""Shared preprocessing for fraud detection baselines."""

from pathlib import Path

import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
FEATURE_CONFIG = ROOT / "configs" / "base_features.yaml"


def load_feature_columns():
    """Load features from the team's YAML configuration."""
    with FEATURE_CONFIG.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    numeric = list(config["features"]["numeric"])
    categorical = list(config["features"]["categorical"])

    if set(numeric) & set(categorical):
        raise ValueError("Numeric and categorical columns overlap.")

    if set(numeric + categorical) & set(config["excluded_fields"]):
        raise ValueError("Excluded fields found in model features.")

    return numeric, categorical


def build_preprocessor(numeric_features=None, categorical_features=None):
    """Create an unfitted transformer for configured or explicit feature columns.

    Explicit columns support compatible feature extensions (for example
    behavioral numeric columns) while the no-argument baseline API remains
    unchanged. ID, target, timestamp, and other configured excluded fields are
    rejected in either mode.
    """
    if numeric_features is None and categorical_features is None:
        numeric, categorical = load_feature_columns()
    elif numeric_features is None or categorical_features is None:
        raise ValueError("Provide both numeric_features and categorical_features, or neither.")
    else:
        numeric = list(numeric_features)
        categorical = list(categorical_features)
        with FEATURE_CONFIG.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        excluded = set(config.get("excluded_fields", []))
        all_columns = numeric + categorical
        if not all(isinstance(column, str) and column for column in all_columns):
            raise ValueError("Feature names must be non-empty strings.")
        if len(set(numeric)) != len(numeric) or len(set(categorical)) != len(categorical):
            raise ValueError("Feature columns must not contain duplicates.")
        if set(numeric) & set(categorical):
            raise ValueError("Numeric and categorical columns overlap.")
        if set(all_columns) & excluded:
            raise ValueError("Excluded fields found in model features.")
        if not numeric and not categorical:
            raise ValueError("At least one feature column is required.")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="__MISSING__",
            ),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        sparse_threshold=1.0,
    )
