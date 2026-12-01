"""Unit tests for the imbalance handling module."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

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
