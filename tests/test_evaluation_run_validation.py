"""End-to-end test of the validation evaluation CLI on mock data."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from src.evaluation import run_validation
from src.evaluation.plots import plot_confusion_matrices, plot_pr_curves


def test_run_validation_on_mock(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_validation", "--dataset", "mock",
                                      "--output-dir", str(tmp_path)])
    run_validation.run()

    table = pd.read_csv(tmp_path / "validation_metrics.csv")
    assert len(table) == 3
    assert set(table["strategy"]) == {"undersampling", "oversampling", "class_weight"}
    assert (table["fpr"] <= table["target_fpr"]).all()
    assert table["pr_auc"].is_monotonic_decreasing

    for run_id in table["run_id"]:
        locked = json.loads((tmp_path / "thresholds" / f"{run_id}.json").read_text())
        assert locked["selected_on"] == "validation"

    assert (tmp_path / "pr_curves.png").stat().st_size > 0
    assert (tmp_path / "confusion_matrices.png").stat().st_size > 0


def test_mismatched_labels_are_caught(tmp_path, monkeypatch):
    """Shuffled labels change AP, which must disagree with metrics.csv."""
    labels = run_validation.load_mock_labels()
    labels["is_fraud"] = np.random.default_rng(0).permutation(labels["is_fraud"].to_numpy())
    labels_path = tmp_path / "labels.csv"
    labels.to_csv(labels_path, index=False)

    monkeypatch.setattr(run_validation, "load_mock_labels", lambda: pd.read_csv(labels_path, dtype={"trans_num": "string"}))
    monkeypatch.setattr(sys, "argv", ["run_validation", "--dataset", "mock",
                                      "--output-dir", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="differs from metrics.csv"):
        run_validation.run()


def test_plots_reject_empty(tmp_path):
    with pytest.raises(ValueError):
        plot_pr_curves([], tmp_path / "a.png")
    with pytest.raises(ValueError):
        plot_confusion_matrices([], tmp_path / "b.png")