"""End-to-end test of validation evaluation using checked-in synthetic labels."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from src.evaluation import run_validation
from src.evaluation.plots import plot_confusion_matrices, plot_pr_curves


def _write_mock_predictions(directory):
    labels = run_validation.load_mock_labels()
    scores = np.where(labels["is_fraud"].to_numpy() == 1, 0.9, 0.1)
    frame = pd.DataFrame({
        "trans_num": labels["trans_num"].astype("string"),
        "score": scores,
        "model_id": "synthetic_model",
        "split": "validation",
    })
    predictions = []
    metrics = []
    for strategy in ("undersampling", "oversampling", "class_weight"):
        run_id = f"synthetic_model_{strategy}"
        path = directory / f"{run_id}_predictions.csv"
        frame.to_csv(path, index=False)
        predictions.append(str(path))
        metrics.append({
            "model_id": "synthetic_model",
            "strategy": strategy,
            "feature_set": "synthetic_mock_v1",
            "seed": 42,
            "split_hash": "synthetic-split-hash",
            "average_precision": 1.0,
        })
    pd.DataFrame(metrics).to_csv(directory / "metrics.csv", index=False)
    return labels, predictions


def test_run_validation_on_mock(tmp_path, monkeypatch):
    _, predictions = _write_mock_predictions(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_validation", "--dataset", "mock", "--predictions", *predictions,
        "--output-dir", str(tmp_path),
    ])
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
    """Inverted synthetic labels change AP, which must disagree with metrics.csv."""
    labels, predictions = _write_mock_predictions(tmp_path)
    labels["is_fraud"] = 1 - labels["is_fraud"]

    monkeypatch.setattr(run_validation, "load_mock_labels", lambda: labels)
    monkeypatch.setattr(sys, "argv", [
        "run_validation", "--dataset", "mock", "--predictions", *predictions,
        "--output-dir", str(tmp_path / "out"),
    ])
    with pytest.raises(ValueError, match="differs from metrics.csv"):
        run_validation.run()


def test_plots_reject_empty(tmp_path):
    with pytest.raises(ValueError):
        plot_pr_curves([], tmp_path / "a.png")
    with pytest.raises(ValueError):
        plot_confusion_matrices([], tmp_path / "b.png")
