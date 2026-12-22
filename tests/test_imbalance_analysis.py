"""Unit tests for IM-01 and IM-02 imbalance analysis formulas."""

import math
import pytest

from src.imbalance.analyze_im01_im02 import (
    compute_class_stats,
    compute_metric_sensitivity,
)


def test_compute_class_stats_formulas():
    # Exact Sparkov train counts.
    stats = compute_class_stats("train", n_neg=1_031_372, n_pos=5_968)
    assert stats["total"] == 1_037_340
    assert stats["fraud"] == 5_968
    assert stats["non_fraud"] == 1_031_372
    assert math.isclose(stats["fraud_rate"], 5_968 / 1_037_340, rel_tol=1e-12)
    assert math.isclose(stats["fraud_rate_pct"], stats["fraud_rate"] * 100.0, rel_tol=1e-12)
    assert math.isclose(stats["imbalance_ratio"], 1_031_372 / 5_968, rel_tol=1e-12)
    assert stats["ir_label"] == "1:172.82"
    assert math.isclose(stats["dummy_all_zero_accuracy"], 1_031_372 / 1_037_340, rel_tol=1e-12)
    assert stats["dummy_all_zero_recall"] == 0.0


def test_compute_class_stats_zero_pos_and_invalid():
    stats = compute_class_stats("empty_pos", n_neg=100, n_pos=0)
    assert math.isinf(stats["imbalance_ratio"])
    assert stats["ir_label"] == "undefined"
    assert stats["dummy_all_zero_accuracy"] == 1.0

    with pytest.raises(ValueError):
        compute_class_stats("zero", n_neg=0, n_pos=0)
    with pytest.raises(ValueError):
        compute_class_stats("neg", n_neg=-1, n_pos=5)


def test_base_rate_effect_on_precision():
    # Same Recall and FPR, much lower fraud rate -> dramatically lower Precision.
    high_rate = compute_metric_sensitivity("high", n_total=100_000, fraud_rate=0.05, recall=0.95, fpr=0.01)
    low_rate = compute_metric_sensitivity("low", n_total=100_000, fraud_rate=0.004, recall=0.95, fpr=0.01)

    assert math.isclose(high_rate["tp"] + high_rate["fn"], 5_000, rel_tol=1e-12)
    assert math.isclose(low_rate["tp"] + low_rate["fn"], 400, rel_tol=1e-12)
    assert low_rate["precision"] < high_rate["precision"]
    assert math.isclose(low_rate["precision"], 380 / (380 + 996), rel_tol=1e-12)
    assert math.isclose(low_rate["alert_rate"], (380 + 996) / 100_000, rel_tol=1e-12)
