"""Tests for src.evaluation.threshold."""

import numpy as np
import pytest

from src.evaluation.metrics import threshold_metrics
from src.evaluation.threshold import (
    load_evaluation_config,
    load_threshold,
    recall_at_fpr,
    save_threshold,
    select_threshold,
    threshold_curve,
    threshold_for_fpr,
    threshold_max_f1,
)


def _data(n=3000, seed=0, rounded=False):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(int)
    s = np.clip(rng.random(n) * 0.7 + y * 0.3, 0, 1)
    if rounded:  # many tied scores
        s = np.round(s, 2)
    return y, s


def _brute_force(y, s):
    """Evaluate every distinct score as a threshold, the slow obvious way."""
    return {t: threshold_metrics(y, s, t) for t in np.unique(s)}


@pytest.mark.parametrize("rounded", [False, True])
def test_curve_matches_brute_force(rounded):
    y, s = _data(rounded=rounded)
    curve = threshold_curve(y, s)
    brute = _brute_force(y, s)
    for i, t in enumerate(curve["thresholds"]):
        assert curve["tp"][i] == brute[t]["tp"]
        assert curve["fp"][i] == brute[t]["fp"]
        assert curve["fpr"][i] == pytest.approx(brute[t]["fpr"])


@pytest.mark.parametrize("rounded", [False, True])
@pytest.mark.parametrize("target", [0.001, 0.01, 0.05, 0.2])
def test_threshold_for_fpr_is_best_valid_threshold(rounded, target):
    y, s = _data(rounded=rounded)
    t = threshold_for_fpr(y, s, target)
    chosen = threshold_metrics(y, s, t)
    assert chosen["fpr"] <= target

    # No other threshold under the FPR cap has a higher recall.
    best_recall = max(m["recall"] for m in _brute_force(y, s).values() if m["fpr"] <= target)
    assert chosen["recall"] == pytest.approx(best_recall)


def test_ties_are_alerted_together():
    y = np.array([1, 0, 0, 0])
    s = np.array([0.9, 0.5, 0.5, 0.1])
    # Alerting the tied 0.5 pair gives FPR 2/3, above the cap.
    assert threshold_for_fpr(y, s, 0.4) == pytest.approx(0.9)


def test_cap_impossible_means_alert_nothing():
    y = np.array([0, 1, 0])
    s = np.array([0.9, 0.5, 0.1])
    t = threshold_for_fpr(y, s, 0.0)
    assert t > 0.9
    assert threshold_metrics(y, s, t)["tp"] + threshold_metrics(y, s, t)["fp"] == 0


def test_max_f1_matches_brute_force():
    y, s = _data(rounded=True)
    t = threshold_max_f1(y, s)
    best = max(m["f1"] for m in _brute_force(y, s).values())
    assert threshold_metrics(y, s, t)["f1"] == pytest.approx(best)


def test_recall_at_fpr_row():
    y, s = _data()
    row = recall_at_fpr(y, s, 0.01)
    assert row["target_fpr"] == 0.01
    assert row["fpr"] <= 0.01
    assert 0 <= row["recall"] <= 1


def test_needs_both_classes():
    with pytest.raises(ValueError, match="both classes"):
        threshold_for_fpr([0, 0], [0.1, 0.2], 0.01)


def test_select_save_load_roundtrip(tmp_path):
    y, s = _data()
    record = select_threshold(y, s, method="target_fpr", target_fpr=0.01)
    path = save_threshold(
        tmp_path / "threshold.json",
        record,
        model_id="lgbm",
        feature_set="baseline_v1",
        strategy="none",
        seed=42,
    )
    loaded = load_threshold(path)
    assert loaded["threshold"] == pytest.approx(record["threshold"])
    assert loaded["model_id"] == "lgbm"
    assert loaded["selected_on"] == "validation"


def test_cannot_lock_threshold_not_from_validation(tmp_path):
    with pytest.raises(ValueError, match="validation"):
        save_threshold(tmp_path / "t.json", {"threshold": 0.5, "selected_on": "test"})


def test_unknown_method():
    y, s = _data()
    with pytest.raises(ValueError, match="Unknown"):
        select_threshold(y, s, method="magic")


def test_config_loads():
    config = load_evaluation_config()
    assert 0 < config["threshold"]["target_fpr"] < 1