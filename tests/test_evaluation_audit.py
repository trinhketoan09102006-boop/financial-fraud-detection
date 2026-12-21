"""Tests for the V-01 evaluation protocol audit."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src.evaluation import audit


def _run_static(a):
    frames, registry = audit.check_experiment_files(a)
    audit.check_cross_file_ap(a, frames, registry)
    audit.check_sampling(a)
    _, abl_v, abl_t = audit.check_lock(a)
    audit.check_tables(a, abl_v, abl_t, 0.01)
    audit.check_committed_predictions(a)
    audit.check_code(a)
    return pd.DataFrame(a.rows)


def test_committed_results_have_no_fail():
    table = _run_static(audit.Audit())
    assert not (table["status"] == "FAIL").any(), table[table["status"] == "FAIL"].to_dict("records")
    assert {"C01", "C06", "C11", "C15", "C18", "C23"} <= set(table["check"])


@pytest.fixture
def repo_copy(tmp_path, monkeypatch):
    for folder in ("results", "configs", "src"):
        shutil.copytree(audit.ROOT / folder, tmp_path / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "mock"))
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    return tmp_path


def test_changed_test_threshold_is_caught(repo_copy):
    path = repo_copy / audit.ABL / "test/ablation_test.csv"
    table = pd.read_csv(path)
    table.loc[table["config"] == "M4", "threshold"] = 0.5
    table.to_csv(path, index=False, lineterminator="\n")

    a = audit.Audit()
    audit.check_lock(a)
    status = {r["check"]: r["status"] for r in a.rows}
    assert status["C11"] == "FAIL"
    assert status["C14"] == "FAIL"  # results changed after the test hash was recorded


def test_ap_mismatch_between_files_is_caught(repo_copy):
    path = repo_copy / "results/behavioral/sparkov/metrics.csv"
    table = pd.read_csv(path)
    table.loc[table["experiment_id"] == "E6", "average_precision"] += 0.01
    table.to_csv(path, index=False)

    a = audit.Audit()
    frames, registry = audit.check_experiment_files(a)
    audit.check_cross_file_ap(a, frames, registry)
    status = {r["check"]: r["status"] for r in a.rows}
    assert status["C06"] == "FAIL" and status["C07"] == "FAIL"


def test_test_rows_in_committed_predictions_are_caught(repo_copy):
    path = repo_copy / "results/imbalance/sparkov/lgbm_oversampling_predictions.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "split"] = "test"
    frame.to_csv(path, index=False)

    a = audit.Audit()
    audit.check_committed_predictions(a)
    assert {r["check"]: r["status"] for r in a.rows}["C19"] == "FAIL"


def test_with_data_checks(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    split_dir = tmp_path / "data/splits"
    split_dir.mkdir(parents=True)
    start = {"train": "2019-01-01", "validation": "2020-03-07", "test": "2020-06-22"}
    for split, n in (("train", 400), ("validation", 200), ("test", 200)):
        pd.DataFrame({
            "trans_num": [f"{split}-{i}" for i in range(n)],
            "cc_num": rng.integers(0, 30, n).astype(str),
            "timestamp": pd.date_range(start[split], periods=n, freq="min"),
            "is_fraud": (rng.random(n) < 0.1).astype(int),
        }).to_parquet(split_dir / f"{split}.parquet")

    val = pd.read_parquet(split_dir / "validation.parquet")
    pred_dir = tmp_path / "results/imbalance/x"
    pred_dir.mkdir(parents=True)
    scores = rng.random(len(val))
    pd.DataFrame({"trans_num": val["trans_num"], "model_id": "lgbm", "score": scores,
                  "split": "validation"}).to_csv(pred_dir / "lgbm_oversampling_predictions.csv", index=False)
    from sklearn.metrics import average_precision_score
    pd.DataFrame([{"model_id": "lgbm", "strategy": "oversampling",
                   "average_precision": average_precision_score(val["is_fraud"], scores)}]
                 ).to_csv(pred_dir / "metrics.csv", index=False)

    monkeypatch.setattr(audit, "ROOT", tmp_path)
    a = audit.Audit()
    audit.check_with_data(a, ["results/imbalance/x/lgbm_oversampling_predictions.csv"])
    status = {r["check"]: r["status"] for r in a.rows}
    assert status["D01"] == "PASS" and status["D02"] == "PASS" and "D03" in status


def test_rates_from_counts():
    assert audit.rates(2, 2, 5, 1) == pytest.approx((0.5, 2 / 3, 4 / 7, 2 / 7))
    assert audit.rates(0, 0, 10, 3) == (0.0, 0.0, 0.0, 0.0)


def test_line_ending_normalized_hash(tmp_path):
    lf, crlf = tmp_path / "a.csv", tmp_path / "b.csv"
    lf.write_bytes(b"x,y\n1,2\n")
    crlf.write_bytes(b"x,y\r\n1,2\r\n")
    assert audit.sha256_normalized(lf) == audit.sha256_normalized(crlf)
