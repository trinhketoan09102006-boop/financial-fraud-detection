"""Input validation for the operational metrics (K01).

Each bad input must stop the run before any metric or file is produced.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.data.split import stable_split_hash
from src.evaluation import operational
from src.evaluation.operational import (
    InputValidationError,
    at_threshold,
    run_operational,
    top_k_metrics,
)

CONFIGS = ["M1", "M2", "M3", "M4"]


def _write_case(tmp_path):
    """A 12-transaction dataset: 6 validation, 6 test, 2 frauds per split."""
    ids = [f"t{i:02d}" for i in range(12)]
    split = ["validation"] * 6 + ["test"] * 6
    is_fraud = [1, 0, 1, 0, 0, 0] * 2
    ts = pd.date_range("2020-06-01", periods=12, freq="12h")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame({"trans_num": ids, "is_fraud": is_fraud, "timestamp": ts}).to_csv(
        data_dir / "mock_transactions.csv", index=False)
    manifest = pd.DataFrame({"trans_num": ids, "split": split})
    manifest.to_csv(data_dir / "mock_split_manifest.csv", index=False)

    base = tmp_path / "ablation"
    (base / "predictions").mkdir(parents=True)
    lock = {"dataset": "mock", "split_hash": stable_split_hash(manifest),
            "models": {m: {"threshold": 0.5} for m in CONFIGS}}
    (base / "lock.json").write_text(json.dumps(lock), encoding="utf-8")

    scores = [0.9, 0.8, 0.7, 0.2, 0.1, 0.05]
    for s_name, part in (("validation", ids[:6]), ("test", ids[6:])):
        for m in CONFIGS:
            pd.DataFrame({"trans_num": part, "model_id": m, "score": scores, "split": s_name}).to_csv(
                base / "predictions" / f"{m}_{s_name}.csv", index=False)
    return base, data_dir


def _edit(base, name, fn):
    path = base / "predictions" / name
    fn(pd.read_csv(path, dtype={"trans_num": str})).to_csv(path, index=False)


def _run(base, data_dir):
    return run_operational("mock", base=base, data_dir=data_dir)


def _no_outputs(base):
    out = base / "operational"
    return not (out / "precision_recall_at_k.csv").exists() and not (out / "alert_volume_at_threshold.csv").exists()


@pytest.fixture
def case(tmp_path):
    return _write_case(tmp_path)


def test_valid_inputs_still_run(case):
    base, data_dir = case
    topk, thr = _run(base, data_dir)
    assert set(thr["config"]) == set(CONFIGS) and set(thr["split"]) == {"validation", "test"}
    for name in ["precision_recall_at_k.csv", "alert_volume_at_threshold.csv",
                 "precision_at_k_validation.png", "precision_at_k_test.png"]:
        assert (base / "operational" / name).is_file()


def test_duplicated_trans_num_is_rejected(case):
    base, data_dir = case
    _edit(base, "M2_validation.csv", lambda d: pd.concat([d, d.iloc[[0]]], ignore_index=True))
    with pytest.raises(InputValidationError, match="duplicated trans_num"):
        _run(base, data_dir)
    assert _no_outputs(base)


def test_missing_transaction_is_rejected(case):
    base, data_dir = case
    _edit(base, "M3_test.csv", lambda d: d.drop(index=2))
    with pytest.raises(InputValidationError, match="have no prediction"):
        _run(base, data_dir)
    assert _no_outputs(base)


def test_nan_score_is_rejected(case):
    base, data_dir = case
    _edit(base, "M1_validation.csv", lambda d: d.assign(score=d["score"].where(d.index != 3, np.nan)))
    with pytest.raises(InputValidationError, match="NaN"):
        _run(base, data_dir)
    assert _no_outputs(base)


@pytest.mark.parametrize("bad", [1.2, -0.1])
def test_score_outside_unit_interval_is_rejected(case, bad):
    base, data_dir = case
    _edit(base, "M4_test.csv", lambda d: d.assign(score=d["score"].where(d.index != 0, bad)))
    with pytest.raises(InputValidationError, match=r"outside \[0, 1\]"):
        _run(base, data_dir)
    assert _no_outputs(base)


def test_prediction_file_from_other_split_is_rejected(case):
    base, data_dir = case
    # The test predictions copied over the validation file: wrong split label and wrong IDs.
    test_pred = pd.read_csv(base / "predictions" / "M1_test.csv", dtype={"trans_num": str})
    test_pred.to_csv(base / "predictions" / "M1_validation.csv", index=False)
    with pytest.raises(InputValidationError, match="split column says"):
        _run(base, data_dir)


def test_ids_from_other_split_are_rejected_without_split_column(case):
    base, data_dir = case
    test_pred = pd.read_csv(base / "predictions" / "M1_test.csv", dtype={"trans_num": str})
    test_pred.drop(columns="split").to_csv(base / "predictions" / "M1_validation.csv", index=False)
    with pytest.raises(InputValidationError, match="have no prediction|not in the validation split"):
        _run(base, data_dir)


def test_labels_from_different_split_are_rejected(case):
    base, data_dir = case
    man = pd.read_csv(data_dir / "mock_split_manifest.csv")
    man.loc[0, "split"] = "test"  # move one transaction to another split
    man.to_csv(data_dir / "mock_split_manifest.csv", index=False)
    with pytest.raises(InputValidationError, match="split hash"):
        _run(base, data_dir)


def test_lock_from_other_dataset_is_rejected(case):
    base, data_dir = case
    lock = json.loads((base / "lock.json").read_text())
    lock["dataset"] = "sparkov"
    (base / "lock.json").write_text(json.dumps(lock))
    with pytest.raises(InputValidationError, match="dataset"):
        _run(base, data_dir)


def test_duplicate_cannot_inflate_recall_at_k():
    """The reviewer's case: a repeated fraud row lifted Recall@2 from 50% to 100%."""
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    assert top_k_metrics(y, s, 2)["recall_at_k"] == 0.5
    pred = pd.DataFrame({"trans_num": ["a", "a", "b", "c", "d"], "score": [0.9, 0.9, 0.8, 0.7, 0.1]})
    labels = pd.DataFrame({"trans_num": ["a", "b", "c", "d"]})
    with pytest.raises(InputValidationError, match="duplicated"):
        operational.check_predictions(pred, labels, "test")


@pytest.mark.parametrize("y, s, k, msg", [
    ([1, 0, 1], [0.9, np.nan, 0.1], 2, "NaN"),
    ([1, 0, 1], [0.9, np.inf, 0.1], 2, "NaN or infinite"),
    ([1, 0, 1], [0.9, 1.5, 0.1], 2, "outside"),
    ([1, 0], [0.9, 0.5, 0.1], 2, "equally long"),
    ([1, 0, 2], [0.9, 0.5, 0.1], 2, "0 or 1"),
    ([1, 0, 1], [0.9, 0.5, 0.1], 0, "at least 1"),
    ([], [], 1, "no transactions"),
])
def test_top_k_rejects_bad_arrays(y, s, k, msg):
    with pytest.raises(InputValidationError, match=msg):
        top_k_metrics(np.array(y), np.array(s, dtype=float), k)


def test_at_threshold_rejects_bad_threshold_and_timestamps():
    y, s = np.array([1, 0]), np.array([0.9, 0.1])
    ts = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02"]))
    with pytest.raises(InputValidationError, match="threshold"):
        at_threshold(y, s, ts, 1.5)
    with pytest.raises(InputValidationError, match="timestamps"):
        at_threshold(y, s, pd.Series([pd.Timestamp("2020-01-01"), pd.NaT]), 0.5)
    assert at_threshold(y, s, ts, 0.5)["tp"] == 1
