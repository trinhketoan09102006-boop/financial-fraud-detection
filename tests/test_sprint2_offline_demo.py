import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from app.offline_demo import DemoError, apply_threshold, run_demo, sha256_file, validate_final


def _development_fixture(tmp_path):
    root = tmp_path
    root.mkdir(parents=True, exist_ok=True)
    (root / "models").mkdir()
    (root / "meta").mkdir()
    (root / "inputs").mkdir()
    model = LogisticRegression().fit(
        pd.DataFrame({"amt": [1.0, 2.0, 8.0, 9.0]}),
        [0, 0, 1, 1],
    )
    model_path = root / "models/model.joblib"
    joblib.dump(model, model_path)
    model_hash = sha256_file(model_path)
    split_hash = "a" * 64
    metadata_path = root / "meta/model.json"
    metadata_path.write_text(json.dumps({
        "model_id": "toy",
        "feature_set": "baseline_v1",
        "features": ["amt"],
        "split_hash": split_hash,
        "models": {"toy": {"model_sha256": model_hash}},
    }), encoding="utf-8")
    threshold_path = root / "meta/threshold.json"
    threshold_path.write_text(json.dumps({
        "model_id": "toy",
        "feature_set": "baseline_v1",
        "split_hash": split_hash,
        "selected_on": "validation",
        "threshold": 0.5,
    }), encoding="utf-8")
    pd.DataFrame({
        "trans_num": ["mock-a", "mock-b", "mock-c"],
        "amt": [1.5, 8.5, 9.0],
    }).to_csv(root / "inputs/transactions.csv", index=False)
    pd.DataFrame({
        "trans_num": ["mock-a", "mock-b", "mock-c"],
        "split": ["validation", "validation", "test"],
    }).to_csv(root / "inputs/manifest.csv", index=False)
    config = {
        "mode": "development",
        "output_dir": "outputs/dev",
        "development": {
            "model_id": "toy",
            "feature_set": "baseline_v1",
            "model_path": "models/model.joblib",
            "model_sha256": model_hash,
            "model_metadata_path": "meta/model.json",
            "threshold_path": "meta/threshold.json",
            "split_hash": split_hash,
            "numeric_features": ["amt"],
            "categorical_features": [],
            "feature_order": ["amt"],
            "input_path": "inputs/transactions.csv",
            "sample_manifest_path": "inputs/manifest.csv",
            "sample_split": "validation",
            "split_context": "synthetic_validation",
            "sample_limit": 2,
        },
    }
    return root, config


def test_development_demo_writes_scores_summary_and_non_identifying_log(tmp_path):
    root, config = _development_fixture(tmp_path)
    result = run_demo(config, root=root)

    predictions = result["predictions"]
    assert len(predictions) == 2
    assert predictions.sample_id.tolist() == ["DEMO-0001", "DEMO-0002"]
    assert predictions.predicted_label.tolist() == (predictions.score >= 0.5).astype(int).tolist()
    assert set(predictions.alert_status) <= {"FRAUD ALERT", "NO ALERT"}
    assert set(predictions.alert_status) == {"FRAUD ALERT", "NO ALERT"}
    assert "trans_num" not in predictions.columns
    log = json.loads((result["run_dir"] / "execution.log.json").read_text("utf-8"))
    assert log["execution_status"] == "PASS"
    assert log["input_count"] == log["output_count"] == 2
    assert "mock-a" not in json.dumps(log)


def test_threshold_uses_inclusive_boundary_and_rejects_invalid_values():
    assert apply_threshold([0.49, 0.5, 0.51], 0.5).tolist() == [False, True, True]
    with pytest.raises(DemoError, match="Threshold"):
        apply_threshold([0.2], float("nan"))


def test_development_demo_rejects_mismatched_threshold_metadata(tmp_path):
    root, config = _development_fixture(tmp_path)
    threshold_path = root / config["development"]["threshold_path"]
    threshold = json.loads(threshold_path.read_text("utf-8"))
    threshold["split_hash"] = "b" * 64
    threshold_path.write_text(json.dumps(threshold), encoding="utf-8")
    with pytest.raises(DemoError, match="Threshold split hash"):
        run_demo(config, root=root)


def test_development_demo_rejects_wrong_model_checksum_and_feature_order(tmp_path):
    root, config = _development_fixture(tmp_path)
    config["development"]["model_sha256"] = "0" * 64
    with pytest.raises(DemoError, match="Model checksum"):
        run_demo(config, root=root)

    root, config = _development_fixture(tmp_path / "second")
    config["development"]["feature_order"] = ["wrong_feature"]
    with pytest.raises(DemoError, match="Fitted model feature order"):
        run_demo(config, root=root)


def test_development_demo_rejects_duplicate_input_ids(tmp_path):
    root, config = _development_fixture(tmp_path)
    pd.DataFrame({
        "trans_num": ["mock-a", "mock-a"],
        "amt": [1.0, 2.0],
    }).to_csv(root / "inputs/transactions.csv", index=False)
    with pytest.raises(DemoError, match="duplicate transaction IDs"):
        run_demo(config, root=root)


def test_final_mode_refuses_unlocked_or_incomplete_handoff(tmp_path):
    config = {"final": {"lock_status": "pending"}}
    with pytest.raises(DemoError, match="FINAL E2E NOT VERIFIED"):
        validate_final(config, root=tmp_path)
    with pytest.raises(DemoError, match="FINAL E2E NOT VERIFIED"):
        run_demo(config, mode="final", root=tmp_path)
    logs = list((tmp_path / "results/sprint2/final").glob("*/execution.log.json"))
    assert len(logs) == 1
    failure_log = json.loads(logs[0].read_text("utf-8"))
    assert failure_log["execution_status"] == "BLOCKED"
    assert failure_log["input_count"] is None
