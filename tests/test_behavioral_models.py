
"""Tests for Sprint 2 behavioral model experiments."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.features.behavioral import FEATURES
from src.models.preprocessing import load_feature_columns
from src.models.train import load_model_config, train
from src.models.predict import prediction_frame

from src.models.run_behavioral import (
    CONFIG_PATH,
    BASELINE_CONFIG,
    EXPERIMENT_IDS,
    validate_config,
    sha256_file,
)


def test_behavioral_config():
    config = load_model_config(CONFIG_PATH)
    validate_config(config)

    assert config["experiment_ids"] == {
        "lr": "E4",
        "rf": "E5",
        "lgbm": "E6",
    }


def test_same_baseline_hyperparameters():
    baseline = load_model_config(BASELINE_CONFIG)
    behavioral = load_model_config(CONFIG_PATH)

    assert baseline["models"] == behavioral["models"]


def test_feature_contract():
    numeric, categorical = load_feature_columns()
    columns = numeric + FEATURES + categorical

    assert len(numeric) == 7
    assert len(FEATURES) == 10
    assert len(categorical) == 2
    assert len(columns) == 19
    assert len(set(columns)) == 19

    excluded = {
        "trans_num",
        "cc_num",
        "timestamp",
        "is_fraud",
        "source_dataset",
    }

    assert not set(columns) & excluded


@pytest.mark.parametrize(
    "key,value",
    [
        ("seed", 123),
        ("sampling_strategy", "oversampling"),
        ("evaluation_split", "test"),
        ("feature_set", "baseline_v1"),
        ("dataset", "unknown"),
    ],
)
def test_reject_invalid_experiment_settings(key, value):
    config = deepcopy(load_model_config(CONFIG_PATH))
    config["experiment"][key] = value

    with pytest.raises(ValueError):
        validate_config(config)


def test_reject_changed_hyperparameters():
    config = deepcopy(load_model_config(CONFIG_PATH))
    config["models"]["rf"]["n_estimators"] = 10

    with pytest.raises(ValueError):
        validate_config(config)


def test_reject_invalid_experiment_ids():
    config = deepcopy(load_model_config(CONFIG_PATH))
    config["experiment_ids"]["lr"] = "E1"

    with pytest.raises(ValueError):
        validate_config(config)


def test_sha256_file(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"abc")

    assert sha256_file(path) == (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(42)

    numeric, categorical = load_feature_columns()
    numeric = numeric + FEATURES

    n_rows = 120

    X = pd.DataFrame({
        column: rng.uniform(0, 10, n_rows)
        for column in numeric
    })

    X["merchant"] = ["merchant_a", "merchant_b"] * 60
    X["category"] = ["food", "shopping"] * 60

    # Historical statistics can be undefined.
    X.loc[0, "hist_amt_mean"] = np.nan
    X.loc[1, "hist_amt_std"] = np.nan
    X.loc[2, "amt_ratio"] = np.nan
    X.loc[3, "txn_recency"] = np.nan
    X.loc[4, "hour_deviation"] = np.nan

    y = pd.Series([0, 0, 0, 1] * 30)

    X_train = X.iloc[:100].copy()
    y_train = y.iloc[:100].copy()

    X_val = X.iloc[100:].copy()

    # Validation contains an unseen merchant and extreme amount.
    X_val["merchant"] = "unseen_merchant"
    X_val["amt"] = 1000000.0

    ids = pd.Series([
        f"validation_{i}"
        for i in range(len(X_val))
    ])

    return (
        X_train,
        y_train,
        X_val,
        ids,
        numeric,
        categorical,
    )


@pytest.mark.parametrize("model_id", list(EXPERIMENT_IDS))
def test_behavioral_model_smoke(model_id, synthetic_data):
    (
        X_train,
        y_train,
        X_val,
        ids,
        numeric,
        categorical,
    ) = synthetic_data

    model, elapsed = train(
        {
            "model_id": model_id,
            "seed": 42,
            "config_path": CONFIG_PATH,
            "numeric_features": numeric,
            "categorical_features": categorical,
        },
        X_train,
        y_train,
    )

    assert elapsed >= 0

    preprocessor = model.named_steps["preprocessor"]

    numeric_pipeline = preprocessor.named_transformers_[
        "numeric"
    ]

    imputer = numeric_pipeline.named_steps["imputer"]
    scaler = numeric_pipeline.named_steps["scaler"]

    # Median and scaling statistics must come from train only.
    expected_medians = X_train[numeric].median().to_numpy()

    np.testing.assert_allclose(
        imputer.statistics_,
        expected_medians,
    )

    imputed_train = imputer.transform(X_train[numeric])

    np.testing.assert_allclose(
        scaler.mean_,
        imputed_train.mean(axis=0),
    )

    encoder = (
        preprocessor.named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    assert "unseen_merchant" not in encoder.categories_[0]

    predictions = prediction_frame(
        model,
        X_val,
        ids,
        model_id,
        "validation",
    )

    assert len(predictions) == len(X_val)
    assert predictions["trans_num"].is_unique
    assert predictions["trans_num"].tolist() == ids.tolist()
    assert predictions["score"].between(0, 1).all()
    assert np.isfinite(predictions["score"]).all()
    assert predictions["split"].eq("validation").all()
    assert predictions["model_id"].eq(model_id).all()

    feature_names = preprocessor.get_feature_names_out()

    assert len(feature_names) >= 19
    assert "numeric__txn_count_1h" in feature_names
    assert "numeric__hour_deviation" in feature_names
