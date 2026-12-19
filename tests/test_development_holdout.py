
"""Safety tests for the locked development holdout runner."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.models import run_development_holdout as runner


@pytest.mark.parametrize(
    "path",
    [
        "data/splits/test.parquet",
        "data/features/behavioral_v1/test.parquet",
    ],
)
def test_locked_test_access_rejected(path):
    with pytest.raises(
        ValueError,
        match="Locked test access forbidden",
    ):
        runner.repo_path(path)


def test_invalid_lock_checksum(monkeypatch, tmp_path):
    directory = tmp_path / "study_locks"
    directory.mkdir()

    (directory / "example.json").write_text(
        "{}",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        runner,
        "RESULTS",
        tmp_path,
    )

    with pytest.raises(
        ValueError,
        match="Study lock SHA-256 mismatch",
    ):
        runner.verify_lock("example", "0" * 64)


def test_check_only_does_not_load_holdout(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        runner,
        "verify_lock",
        lambda *args: (tmp_path, {}),
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Check-only must not load holdout.")

    monkeypatch.setattr(
        runner,
        "load_study_data",
        forbidden,
    )

    runner.run(
        "example",
        "0" * 64,
        check_only=True,
    )


def test_evaluate_model_uses_frozen_threshold(monkeypatch):
    features = ["amt", "category"]

    params = {"random_state": 42}

    classifier = SimpleNamespace(
        get_params=lambda deep=False: params
    )

    model = SimpleNamespace(
        feature_names_in_=np.array(features),
        steps=[("classifier", classifier)],
    )

    holdout = SimpleNamespace(
        X=pd.DataFrame({
            "amt": [10, 20, 30, 40],
            "category": ["a", "b", "a", "b"],
        }),
        y=pd.Series([0, 1, 0, 1]),
        ids=pd.Series(["t1", "t2", "t3", "t4"]),
    )

    item = {
        "experiment_id": "FA0",
        "model_path": "artifacts/example.joblib",
        "features": features,
        "params": params,
        "threshold": 0.7,
    }

    monkeypatch.setattr(
        runner.joblib,
        "load",
        lambda path: model,
    )

    def fake_prediction(model, X, ids, model_id, split):
        assert list(X.columns) == features
        assert split == "development_holdout"

        return pd.DataFrame({
            "trans_num": ids,
            "score": [0.2, 0.8, 0.6, 0.4],
            "model_id": model_id,
            "split": split,
        })

    monkeypatch.setattr(
        runner,
        "prediction_frame",
        fake_prediction,
    )

    metrics, prediction = runner.evaluate_model(
        item,
        holdout,
    )

    assert metrics["threshold"] == pytest.approx(0.7)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["fpr"] == pytest.approx(0.0)
    assert metrics["average_precision"] == pytest.approx(5 / 6)

    assert prediction["trans_num"].tolist() == [
        "t1", "t2", "t3", "t4"
    ]


def test_feature_order_mismatch_rejected(monkeypatch):
    model = SimpleNamespace(
        feature_names_in_=np.array(["category", "amt"])
    )

    monkeypatch.setattr(
        runner.joblib,
        "load",
        lambda path: model,
    )

    item = {
        "experiment_id": "FA0",
        "model_path": "artifacts/example.joblib",
        "features": ["amt", "category"],
    }

    with pytest.raises(
        ValueError,
        match="Feature order mismatch",
    ):
        runner.evaluate_model(item, None)
