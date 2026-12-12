
"""Tests for Sprint 2 behavioral model experiments."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.features.behavioral import FEATURES
from src.models.preprocessing import load_feature_columns
from src.models.train import load_model_config, train
from src.models.predict import prediction_frame
from src.models import run_behavioral as runner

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
def source_files(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    inputs = {}
    for key, relative_path in runner.SOURCE_PATHS.items():
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"value": [1]}).to_parquet(path)
        inputs[key] = sha256_file(path)
    metadata = {"inputs": inputs, "split_hash": runner.EXPECTED_SPLIT_HASH,
                "feature_order": FEATURES}
    feature_dir = tmp_path / "data/features/behavioral_v1"
    feature_dir.mkdir(parents=True)
    (feature_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "data/splits/split_metadata.json").write_text(
        json.dumps({"split_hash": runner.EXPECTED_SPLIT_HASH}), encoding="utf-8"
    )
    return metadata


@pytest.mark.parametrize("key", list(runner.SOURCE_PATHS))
def test_load_data_rejects_modified_source(tmp_path, source_files, key):
    pd.DataFrame({"value": [2]}).to_parquet(tmp_path / runner.SOURCE_PATHS[key])
    with pytest.raises(ValueError, match=f"Source SHA-256 mismatch: {runner.SOURCE_PATHS[key]}"):
        runner.load_data()


@pytest.mark.parametrize("inputs", [None, [], {}, {"processed_sha256": "invalid"}])
def test_reject_invalid_input_provenance(inputs):
    with pytest.raises(ValueError, match="behavioral input"):
        runner.verify_source_checksums({"inputs": inputs})


def test_load_data_checks_fraud_count(tmp_path, monkeypatch, source_files):
    monkeypatch.setattr(runner, "validate_data_artifacts", lambda root: {
        "data_contract": "PASS", "behavioral_checksums": "PASS",
    })
    monkeypatch.setattr(runner, "stable_split_hash", lambda manifest: runner.EXPECTED_SPLIT_HASH)
    monkeypatch.setattr(runner, "EXPECTED_ROWS", {"train": 3, "validation": 3})
    monkeypatch.setattr(runner, "EXPECTED_FRAUD", {"train": 1, "validation": 1})
    numeric, categorical = load_feature_columns()
    for split in ("train", "validation"):
        pd.DataFrame({"value": [1]}).to_parquet(
            tmp_path / "data/features/behavioral_v1" / f"{split}.parquet"
        )
    labels = pd.Series([0, 0, 1])
    monkeypatch.setattr(runner, "prepare_split", lambda tx, manifest, features, split: (
        pd.DataFrame(0, index=range(3), columns=numeric + FEATURES + categorical),
        labels,
        pd.Series([f"{split}-{i}" for i in range(3)]),
    ))
    assert runner.load_data()[-2] == source_files["inputs"]
    labels.iloc[0] = 1
    with pytest.raises(ValueError, match="Unexpected fraud count: train"):
        runner.load_data()


def test_artifact_generation_failure_leaves_destinations_clean(tmp_path, monkeypatch):
    output, artifacts = tmp_path / "results", tmp_path / "models"
    output.mkdir()
    config = load_model_config(CONFIG_PATH)
    X = pd.DataFrame({"amount": [0, 1]})
    y, ids = pd.Series([0, 1]), pd.Series(["first", "second"])
    data = ({"train": (X, y, ids), "validation": (X, y, ids)},
            ["amount"], [], runner.EXPECTED_SPLIT_HASH, {}, {}, "metadata-sha")
    model = SimpleNamespace(
        classes_=[0, 1], predict_proba=lambda X: np.array([[0.9, 0.1], [0.2, 0.8]])
    )
    monkeypatch.setattr(runner, "git_info", lambda: ("commit", ""))
    monkeypatch.setattr(runner, "train", lambda *args: (model, 0.0))

    def fail_dump(model, path):
        assert (next(tmp_path.glob(".results.sprint2-*")) / "lr_predictions.csv").is_file()
        path.write_bytes(b"partial model")
        raise OSError("serialization failed")

    monkeypatch.setattr(runner.joblib, "dump", fail_dump)
    with pytest.raises(OSError, match="serialization failed"):
        with runner.stage_publication(output, artifacts) as (staged_output, staged_artifacts):
            runner.write_run(config, data, staged_output, staged_artifacts, artifacts)
    assert list(tmp_path.iterdir()) == [output]
    assert not list(output.iterdir())


@pytest.mark.parametrize("shared", ["results", "models"])
def test_concurrent_runs_cannot_share_a_destination(tmp_path, shared):
    output, artifacts = tmp_path / "results", tmp_path / "models"
    entered, release = Event(), Event()

    def first_run():
        with runner.stage_publication(output, artifacts) as (staged_output, staged_artifacts):
            (staged_output / "run_metadata.json").write_text("first", encoding="utf-8")
            (staged_artifacts / "model.joblib").write_bytes(b"first")
            entered.set()
            assert release.wait(10)

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(first_run)
        try:
            assert entered.wait(10)
            assert not output.exists() and not artifacts.exists()
            second_output = output if shared == "results" else tmp_path / "other-results"
            second_artifacts = artifacts if shared == "models" else tmp_path / "other-models"
            with pytest.raises(FileExistsError, match="owned by another run"):
                with runner.stage_publication(second_output, second_artifacts):
                    pytest.fail("Second writer acquired a shared destination")
        finally:
            release.set()
        first.result()
    assert (output / "run_metadata.json").read_text(encoding="utf-8") == "first"
    assert (artifacts / "model.joblib").read_bytes() == b"first"
    assert set(tmp_path.iterdir()) == {output, artifacts}


def test_result_publish_failure_rolls_back_models(tmp_path):
    output, artifacts = tmp_path / "results", tmp_path / "models"
    with pytest.raises(OSError):
        with runner.stage_publication(output, artifacts) as (staged_output, staged_artifacts):
            (staged_artifacts / "model.joblib").write_bytes(b"staged")
            output.mkdir()
            (output / "foreign.txt").write_bytes(b"keep")
    assert not artifacts.exists()
    assert list(output.iterdir()) == [output / "foreign.txt"]
    assert (output / "foreign.txt").read_bytes() == b"keep"


def test_completed_run_records_verified_inputs_and_portable_model_paths(
    tmp_path, monkeypatch, synthetic_data
):
    X_train, y_train, X_val, ids, numeric, categorical = synthetic_data
    config = load_model_config(CONFIG_PATH)
    inputs = {"processed_sha256": "a" * 64, "manifest_sha256": "b" * 64}
    prepared = {
        "train": (X_train, y_train, None),
        "validation": (X_val, y_train.iloc[:len(X_val)], ids),
    }
    data = (
        prepared, numeric, categorical, runner.EXPECTED_SPLIT_HASH,
        {"outputs": {"train": {}, "validation": {}}}, inputs, "c" * 64,
    )
    output, artifacts = tmp_path / "results", tmp_path / "models"
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "EXPERIMENT_IDS", {"lr": "E4"})
    monkeypatch.setattr(runner, "git_info", lambda: ("commit", ""))

    with runner.stage_publication(output, artifacts) as (staged_output, staged_artifacts):
        runner.write_run(config, data, staged_output, staged_artifacts, artifacts)

    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    assert metadata["source_checksum_verification"] == "verified"
    assert metadata["behavioral_inputs"] == inputs
    assert metadata["feature_metadata_sha256"] == "c" * 64
    model = metadata["models"]["lr"]
    assert model["model_path"] == "models/lr.joblib"
    assert model["model_sha256"] == sha256_file(tmp_path / model["model_path"])
    assert model["prediction_sha256"] == sha256_file(output / model["prediction_file"])
    assert metadata["metrics_sha256"] == sha256_file(output / "metrics.csv")


@pytest.mark.parametrize("classes,expected", [([1, 0], 0.8), ([0, 1], 0.2)])
def test_prediction_frame_uses_fraud_class_column(classes, expected):
    model = SimpleNamespace(classes_=classes, predict_proba=lambda X: np.array([[0.8, 0.2]]))
    predictions = prediction_frame(model, pd.DataFrame(index=[0]), ["one"], "lr", "validation")
    assert predictions["score"].tolist() == [expected]


def test_prediction_frame_rejects_missing_fraud_class():
    model = SimpleNamespace(classes_=[0], predict_proba=lambda X: np.array([[1.0]]))
    with pytest.raises(ValueError):
        prediction_frame(model, pd.DataFrame(index=[0]), ["one"], "lr", "validation")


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
