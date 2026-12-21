"""Tests for the M1–M4 ablation runner, bootstrap and error analysis."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.evaluation import run_ablation
from src.evaluation.error_analysis import _original_feature
from src.evaluation.stats import _SortedScores, paired_bootstrap
from src.evaluation.threshold import load_evaluation_config


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Send every output of the runner into tmp_path."""
    def fake_paths(dataset):
        base = tmp_path / "ablation"
        return {
            "base": base, "lock": base / "lock.json", "validation": base / "validation",
            "test": base / "test", "predictions": base / "predictions",
            "errors": base / "error_analysis", "models": tmp_path / "models",
        }
    monkeypatch.setattr(run_ablation, "paths", fake_paths)
    monkeypatch.setattr(run_ablation, "ROOT", tmp_path)
    return fake_paths("mock")


def test_full_ablation_on_mock(isolated):
    config = load_evaluation_config()
    lock = run_ablation.stage_validate("mock", config)
    assert set(lock["models"]) == {"M1", "M2", "M3", "M4"}
    assert lock["selected_on"] == "validation" and lock["test_evaluated"] is False

    table = run_ablation.stage_test("mock", config)
    assert list(table["config"]) == ["M1", "M2", "M3", "M4"]
    assert (table["threshold_source"] == "validation (locked)").all()

    # Test uses exactly the thresholds locked on validation.
    for _, row in table.iterrows():
        assert row["threshold"] == pytest.approx(lock["models"][row["config"]]["threshold"])

    rq = pd.read_csv(isolated["test"] / "rq_comparisons.csv")
    assert set(rq["rq"]) == {"RQ1a", "RQ1b", "RQ2a", "RQ2b", "RQ3"}
    assert json.loads(isolated["lock"].read_text())["test_evaluated"] is True

    for name in ["segments.csv", "disagreement_m1_m4.csv", "feature_importance.csv",
                 "alert_explanations.md", "feature_importance.png", "recall_by_category.png"]:
        assert (isolated["errors"] / name).is_file()
    fi = pd.read_csv(isolated["errors"] / "feature_importance.csv")
    assert fi.groupby("config")["gain_share"].sum().round(6).eq(1).all()


def test_relock_after_test_is_refused(isolated):
    config = load_evaluation_config()
    run_ablation.stage_validate("mock", config)
    run_ablation.stage_test("mock", config)
    with pytest.raises(RuntimeError, match="already evaluated"):
        run_ablation.stage_validate("mock", config)


def test_test_stage_needs_lock(isolated):
    with pytest.raises(FileNotFoundError, match="validate"):
        run_ablation.stage_test("mock", load_evaluation_config())


def test_changed_model_file_is_detected(isolated):
    config = load_evaluation_config()
    run_ablation.stage_validate("mock", config)
    with (isolated["models"] / "M4.joblib").open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="changed after locking"):
        run_ablation.stage_test("mock", config)


def test_weighted_ap_matches_sklearn():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    s = np.round(rng.random(5000) * 0.7 + y * 0.3, 2)  # with ties
    w = rng.poisson(1.0, 5000).astype(float)
    sorted_scores = _SortedScores(y, s)
    assert sorted_scores.average_precision() == pytest.approx(average_precision_score(y, s))
    assert sorted_scores.average_precision(w) == pytest.approx(average_precision_score(y, s, sample_weight=w))


def test_bootstrap_same_model_is_zero_and_better_model_wins():
    rng = np.random.default_rng(1)
    y = (rng.random(20000) < 0.02).astype(int)
    weak = rng.normal(0, 1, len(y)) + 1.0 * y
    strong = rng.normal(0, 1, len(y)) + 3.0 * y

    same = paired_bootstrap(y, weak, weak, 1.0, 1.0, n_boot=50)
    assert same["pr_auc"]["diff"] == 0 and same["pr_auc"]["ci_low"] == 0

    better = paired_bootstrap(y, weak, strong, 1.5, 1.5, n_boot=100)
    assert better["pr_auc"]["ci_low"] > 0
    assert better["recall"]["ci_low"] > 0


@pytest.mark.parametrize("name, expected", [
    ("numeric__amt", "amt"),
    ("numeric__txn_count_1h", "txn_count_1h"),
    ("numeric__merchant_distance_km", "merchant_distance_km"),
    ("categorical__merchant_fraud_Kirlin and Sons", "merchant"),
    ("categorical__category_shopping_net", "category"),
])
def test_one_hot_names_map_back(name, expected):
    assert _original_feature(name, ["merchant", "category"]) == expected


def test_operational_metrics_on_mock(isolated, monkeypatch):
    from src.evaluation import operational

    config = load_evaluation_config()
    run_ablation.stage_validate("mock", config)
    run_ablation.stage_test("mock", config)
    topk, thr = operational.run_operational("mock", base=isolated["base"])

    assert set(thr["config"]) == {"M1", "M2", "M3", "M4"}
    assert set(thr["split"]) == {"validation", "test"}
    assert (topk["precision_at_k"].between(0, 1)).all() and (topk["recall_at_k"].between(0, 1)).all()
    # Recall@K can only grow with K.
    for (_, _), g in topk.groupby(["config", "split"]):
        assert g.sort_values("k")["recall_at_k"].is_monotonic_increasing
    assert (isolated["base"] / "operational" / "precision_at_k_test.png").is_file()


def test_top_k_by_hand():
    from src.evaluation.operational import top_k_metrics

    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert top_k_metrics(y, s, 2) == {"k": 2, "tp_at_k": 1, "precision_at_k": 0.5, "recall_at_k": 0.5}
    assert top_k_metrics(y, s, 3)["recall_at_k"] == 1.0
