"""Unit tests for the imbalance handling module."""

import json
import shutil
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse

from src.features.behavioral import FEATURES as BEHAVIORAL_FEATURES
from src.imbalance import run_imbalance
from src.imbalance.strategies import (
    apply_oversampling,
    apply_undersampling,
    get_class_weight_params,
    summarize_class_distribution,
)
from src.imbalance.trainer import train_with_imbalance
from src.models.predict import predict_score, prediction_frame
from src.models.preprocessing import load_feature_columns


@pytest.fixture
def imbalanced_dataset():
    """Create a small imbalanced train/validation dataset matching base_features."""
    numeric, categorical = load_feature_columns()

    def _make_split(n_neg, n_pos, prefix):
        total = n_neg + n_pos
        y = np.array([0] * n_neg + [1] * n_pos)
        rows = []
        for i in range(total):
            rows.append({
                "amt": float((i % 20) * 15 + (100 if y[i] == 1 else 5)),
                "hour": i % 24,
                "day_of_week": i % 7,
                "month": 1,
                "is_weekend": int(i % 7 >= 5),
                "age_at_transaction": 25 + (i % 35),
                "merchant_distance_km": float((i % 50) + (20 if y[i] == 1 else 1)),
                "merchant": f"merchant_{i % 4}",
                "category": "grocery" if i % 2 == 0 else "travel",
            })
        X = pd.DataFrame(rows)[numeric + categorical]
        ids = np.array([f"{prefix}_{i}" for i in range(total)])
        return X, pd.Series(y), ids

    X_train, y_train, _ = _make_split(100, 5, "tr")
    X_val, y_val, val_ids = _make_split(40, 2, "val")
    return X_train, y_train, X_val, y_val, val_ids


def test_undersampling_reproducible_and_ratio():
    X = sparse.csr_matrix(np.arange(220, dtype=float).reshape(110, 2))
    y = np.array([0] * 100 + [1] * 10)

    X_res1, y_res1 = apply_undersampling(X, y, sampling_strategy=0.2, seed=42)
    X_res2, y_res2 = apply_undersampling(X, y, sampling_strategy=0.2, seed=42)

    assert sparse.issparse(X_res1)
    assert np.array_equal(X_res1.toarray(), X_res2.toarray())
    assert np.array_equal(y_res1, y_res2)

    stats = summarize_class_distribution(y, y_res1)
    assert stats["after_pos"] == 10
    assert stats["after_neg"] == 50  # 10 / 0.2
    assert np.isclose(stats["after_pos"] / stats["after_neg"], 0.2)


def test_oversampling_reproducible_and_ratio():
    X = sparse.csr_matrix(np.arange(210, dtype=float).reshape(105, 2))
    y = np.array([0] * 100 + [1] * 5)

    X_res1, y_res1 = apply_oversampling(X, y, sampling_strategy=0.2, seed=42)
    X_res2, y_res2 = apply_oversampling(X, y, sampling_strategy=0.2, seed=42)

    assert sparse.issparse(X_res1)
    assert np.array_equal(X_res1.toarray(), X_res2.toarray())
    assert np.array_equal(y_res1, y_res2)

    stats = summarize_class_distribution(y, y_res1)
    assert stats["after_neg"] == 100
    assert stats["after_pos"] == 20  # 100 * 0.2
    assert np.isclose(stats["after_pos"] / stats["after_neg"], 0.2)


def test_class_weight_params_mapping():
    y = np.array([0] * 100 + [1] * 5)

    assert get_class_weight_params("lr", y) == {"class_weight": "balanced"}
    assert get_class_weight_params("rf", y) == {"class_weight": "balanced"}
    assert get_class_weight_params("lgbm", y) == {"scale_pos_weight": 20.0}
    assert get_class_weight_params(
        "lgbm", y, {"lgbm": {"scale_pos_weight": 7.5}}
    ) == {"scale_pos_weight": 7.5}


@pytest.mark.parametrize("strategy", ["undersampling", "oversampling", "class_weight"])
@pytest.mark.parametrize("model_id", ["lr", "rf", "lgbm"])
def test_train_with_imbalance_pipeline_and_natural_validation(
    model_id, strategy, imbalanced_dataset
):
    X_train, y_train, X_val, y_val, val_ids = imbalanced_dataset
    val_rows_before = len(X_val)
    val_pos_before = int((y_val == 1).sum())

    pipeline, elapsed, stats = train_with_imbalance(
        {"model_id": model_id, "strategy": strategy, "seed": 42},
        X_train,
        y_train,
    )

    assert elapsed >= 0
    assert stats["before_total"] == len(y_train)

    clf = pipeline.named_steps["classifier"]
    if strategy == "class_weight":
        if model_id in ("lr", "rf"):
            assert clf.class_weight == "balanced"
        else:
            assert np.isclose(clf.scale_pos_weight, 100 / 5)

    scores = predict_score(pipeline, X_val)
    assert len(scores) == val_rows_before
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()

    frame = prediction_frame(pipeline, X_val, val_ids, model_id, "validation")
    assert list(frame.columns) == ["trans_num", "model_id", "score", "split"]
    assert len(frame) == val_rows_before
    assert int((y_val == 1).sum()) == val_pos_before


@pytest.fixture
def behavioral_imbalanced_dataset():
    """Create a small imbalanced dataset matching the 19 behavioral_v1 columns."""
    base_numeric, categorical = load_feature_columns()
    numeric = base_numeric + list(BEHAVIORAL_FEATURES)

    def _make_split(n_neg, n_pos):
        total = n_neg + n_pos
        y = np.array([0] * n_neg + [1] * n_pos)
        rows = []
        for i in range(total):
            row = {
                "amt": float((i % 20) * 15 + (100 if y[i] == 1 else 5)),
                "hour": i % 24,
                "day_of_week": i % 7,
                "month": 1,
                "is_weekend": int(i % 7 >= 5),
                "age_at_transaction": 25 + (i % 35),
                "merchant_distance_km": float((i % 50) + (20 if y[i] == 1 else 1)),
                "merchant": f"merchant_{i % 4}" if i % 11 != 0 else None,
                "category": "grocery" if i % 2 == 0 else "travel",
            }
            for idx, feat in enumerate(BEHAVIORAL_FEATURES):
                row[feat] = float((i + idx) % 10) + (3.0 if y[i] == 1 else 0.0)
            rows.append(row)
        X = pd.DataFrame(rows)[numeric + categorical]
        return X, pd.Series(y)

    X_train, y_train = _make_split(80, 6)
    X_val, y_val = _make_split(30, 3)
    return X_train, y_train, X_val, y_val, numeric, categorical


def test_resolve_feature_schema():
    num_base, cat_base, cfg_base = run_imbalance._resolve_feature_schema("baseline_v1")
    assert len(num_base) == 7
    assert len(cat_base) == 2
    assert cfg_base.name == "baseline.yaml"

    num_beh, cat_beh, cfg_beh = run_imbalance._resolve_feature_schema("behavioral_v1")
    assert len(num_beh) == 17
    assert len(cat_beh) == 2
    assert cfg_beh.name == "behavioral.yaml"

    with pytest.raises(ValueError, match="Unknown feature_set"):
        run_imbalance._resolve_feature_schema("unknown_set")


def test_train_with_imbalance_behavioral_19_features_and_lgbm_conflict_cleanup(
    behavioral_imbalanced_dataset, tmp_path
):
    X_train, y_train, X_val, _, numeric, categorical = behavioral_imbalanced_dataset
    assert X_train.shape[1] == 19

    # Create a model config containing conflicting class_weight/is_unbalance for lgbm
    base_cfg = yaml.safe_load(
        (run_imbalance.ROOT / "configs/models/behavioral.yaml").read_text(encoding="utf-8")
    )
    base_cfg["models"]["lgbm"]["class_weight"] = "balanced"
    base_cfg["models"]["lgbm"]["is_unbalance"] = True
    conflict_cfg_path = tmp_path / "conflict_behavioral.yaml"
    conflict_cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    pipeline, elapsed, stats = train_with_imbalance(
        {
            "model_id": "lgbm",
            "strategy": "class_weight",
            "seed": 42,
            "model_config_path": conflict_cfg_path,
            "numeric_features": numeric,
            "categorical_features": categorical,
        },
        X_train,
        y_train,
    )

    assert elapsed >= 0
    assert stats["before_total"] == len(y_train)
    assert stats["after_total"] == len(y_train)
    clf = pipeline.named_steps["classifier"]
    assert np.isclose(clf.scale_pos_weight, 80 / 6)
    assert clf.get_params().get("class_weight") is None
    assert clf.get_params().get("is_unbalance") is None

    scores = predict_score(pipeline, X_val)
    assert len(scores) == len(X_val)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()


def test_train_with_imbalance_strategy_none_and_error_cases(imbalanced_dataset):
    X_train, y_train, _, _, _ = imbalanced_dataset

    pipeline, _, stats = train_with_imbalance(
        {"model_id": "lr", "strategy": "none", "seed": 42},
        X_train,
        y_train,
    )
    assert stats["after_total"] == stats["before_total"]
    assert stats["after_pos"] == stats["before_pos"]
    assert pipeline.named_steps["classifier"].class_weight is None

    with pytest.raises(ValueError, match="Unknown model"):
        train_with_imbalance({"model_id": "xgboost", "strategy": "none"}, X_train, y_train)

    with pytest.raises(ValueError, match="Unknown imbalance strategy"):
        train_with_imbalance({"model_id": "lr", "strategy": "smote"}, X_train, y_train)

    with pytest.raises(ValueError, match="zero positive"):
        get_class_weight_params("lgbm", np.array([0, 0, 0, 0]))


def test_run_imbalance_end_to_end_behavioral_and_joblib_persistence(tmp_path, monkeypatch):
    data_dir = tmp_path / "mock_data"
    data_dir.mkdir()
    shutil.copy(
        run_imbalance.ROOT / "data/samples/mock_transactions.csv",
        data_dir / "mock_transactions.csv",
    )
    shutil.copy(
        run_imbalance.ROOT / "data/samples/mock_split_manifest.csv",
        data_dir / "mock_split_manifest.csv",
    )

    output_dir = tmp_path / "results"
    artifact_dir = tmp_path / "artifacts"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_imbalance.py",
            "--dataset",
            "mock",
            "--feature-set",
            "behavioral_v1",
            "--model-id",
            "lgbm",
            "--strategies",
            "undersampling",
            "class_weight",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            "--artifact-dir",
            str(artifact_dir),
            "--save-models",
        ],
    )
    run_imbalance.run()

    metrics_df = pd.read_csv(output_dir / "metrics.csv")
    sample_df = pd.read_csv(output_dir / "sample_counts.csv")
    meta = json.loads((output_dir / "run_metadata.json").read_text(encoding="utf-8"))

    assert "experiment_id" in metrics_df.columns
    assert list(metrics_df["strategy"]) == ["undersampling", "class_weight"]
    assert list(metrics_df["feature_set"]) == ["behavioral_v1", "behavioral_v1"]
    assert len(sample_df) == 2

    assert meta["status"] == "completed"
    assert meta["dataset"] == "mock"
    assert meta["feature_set"] == "behavioral_v1"
    assert len(meta["feature_order"]) == 19
    assert "versions" in meta and "imbalanced-learn" in meta["versions"]

    for strategy in ("undersampling", "class_weight"):
        pred_file = output_dir / f"lgbm_{strategy}_predictions.csv"
        model_file = artifact_dir / f"lgbm_{strategy}.joblib"
        assert pred_file.is_file()
        assert model_file.is_file()

        key = f"lgbm_{strategy}"
        assert key in meta["models"]
        assert meta["models"][key]["prediction_file"] == pred_file.name
        assert meta["models"][key]["model_sha256"]
        assert meta["models"][key]["prediction_sha256"]

        loaded = joblib.load(model_file)
        assert hasattr(loaded, "predict_proba")
