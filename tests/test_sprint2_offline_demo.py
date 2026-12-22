import json

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sklearn.linear_model import LogisticRegression

from app.offline_demo import (
    EXPECTED_SPLIT_HASH,
    DemoError,
    apply_threshold,
    run_demo,
    sha256_file,
    validate_final,
)
from src.data.split import stable_split_hash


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
    details = result["transaction_details"]
    assert details["sample_id"].tolist() == predictions["sample_id"].tolist()
    assert "amt" in details.columns
    assert "trans_num" not in details.columns
    log = json.loads((result["run_dir"] / "execution.log.json").read_text("utf-8"))
    assert log["execution_status"] == "PASS"
    assert log["input_count"] == log["output_count"] == 2
    assert "mock-a" not in json.dumps(log)


def test_development_demo_preserves_validated_scenario_labels(tmp_path):
    root, config = _development_fixture(tmp_path)
    manifest_path = root / config["development"]["sample_manifest_path"]
    pd.DataFrame({
        "trans_num": ["mock-a", "mock-b", "mock-c"],
        "split": ["validation", "validation", "test"],
        "scenario": ["normal", "suspicious", "near_threshold"],
    }).to_csv(manifest_path, index=False)

    result = run_demo(config, root=root)

    assert result["predictions"]["scenario"].tolist() == ["normal", "suspicious"]
    assert result["transaction_details"]["scenario"].tolist() == ["normal", "suspicious"]


def test_development_demo_rejects_unknown_scenario_label(tmp_path):
    root, config = _development_fixture(tmp_path)
    manifest_path = root / config["development"]["sample_manifest_path"]
    manifest = pd.read_csv(manifest_path)
    manifest["scenario"] = ["normal", "unverified", "near_threshold"]
    manifest.to_csv(manifest_path, index=False)

    with pytest.raises(DemoError, match="invalid development scenario"):
        run_demo(config, root=root)


def test_threshold_uses_inclusive_boundary_and_rejects_invalid_values():
    assert apply_threshold([0.49, 0.5, 0.51], 0.5).tolist() == [False, True, True]
    assert apply_threshold([0.2, 1.0], np.nextafter(1.0, np.inf)).tolist() == [False, False]
    with pytest.raises(DemoError, match="Threshold"):
        apply_threshold([0.2], float("nan"))
    with pytest.raises(DemoError, match="Threshold"):
        apply_threshold([0.2], -0.01)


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


def _final_fixture(root):
    for name in ("models", "metadata", "inputs", "data/splits", "configs"):
        (root / name).mkdir(parents=True, exist_ok=True)

    split_manifest = pd.DataFrame({
        "trans_num": ["train-0", "train-1", "valid-0", "valid-1", "test-high", "test-low"],
        "split": ["train", "train", "validation", "validation", "test", "test"],
    })
    split_hash = stable_split_hash(split_manifest)
    split_manifest.to_parquet(root / "data/splits/split_manifest.parquet", index=False)
    (root / "data/splits/split_metadata.json").write_text(
        json.dumps({"split_hash": split_hash}), encoding="utf-8"
    )

    train = pd.DataFrame({"amt": [0.0, 0.2, 0.8, 1.0]})
    model = LogisticRegression(random_state=42).fit(train, [0, 0, 1, 1])
    model_path = root / "models/final.joblib"
    joblib.dump(model, model_path)
    model_hash = sha256_file(model_path)
    model_config_path = root / "configs/model.json"
    model_config_path.write_text(json.dumps({"model_id": "toy", "feature_order": ["amt"]}), encoding="utf-8")
    model_config_hash = sha256_file(model_config_path)

    threshold_path = root / "metadata/threshold.json"
    threshold = {
        "experiment_id": "synthetic-exp-1",
        "model_id": "toy",
        "feature_set": "synthetic_v1",
        "strategy": "none",
        "seed": 42,
        "split_hash": split_hash,
        "threshold_rule": ">=",
        "selected_on": "validation",
        "lock_status": "locked",
        "threshold": 0.5,
    }
    threshold_path.write_text(json.dumps(threshold), encoding="utf-8")
    threshold_hash = sha256_file(threshold_path)

    model_metadata_path = root / "metadata/model.json"
    model_metadata_path.write_text(json.dumps({
        "experiment_id": "synthetic-exp-1",
        "model_id": "toy",
        "feature_set": "synthetic_v1",
        "features": ["amt"],
        "strategy": "none",
        "seed": 42,
        "split_hash": split_hash,
        "model_commit": "synthetic-commit",
        "model_sha256": model_hash,
        "config_sha256": model_config_hash,
        "lock_status": "locked",
        "test_used_for_selection": False,
    }), encoding="utf-8")

    input_frame = pd.DataFrame({
        "trans_num": ["train-0", "train-1", "valid-0", "valid-1", "test-high", "test-low"],
        "amt": [0.0, 0.2, 0.8, 1.0, 1.0, 0.0],
        "is_fraud": [0, 0, 1, 1, 1, 0],
    })
    input_path = root / "inputs/transactions.csv"
    input_frame.to_csv(input_path, index=False)
    sample_path = root / "inputs/fixed_test_manifest.csv"
    pd.DataFrame({"trans_num": ["test-high", "test-low"], "split": ["test", "test"]}).to_csv(
        sample_path, index=False
    )

    bundle = {
        "model_id": "toy",
        "experiment_id": "synthetic-exp-1",
        "feature_set": "synthetic_v1",
        "strategy": "none",
        "seed": 42,
        "model_path": "models/final.joblib",
        "model_sha256": model_hash,
        "model_metadata_path": "metadata/model.json",
        "model_config_path": "configs/model.json",
        "config_sha256": model_config_hash,
        "model_commit": "synthetic-commit",
        "threshold_path": "metadata/threshold.json",
        "threshold_sha256": threshold_hash,
        "threshold_rule": ">=",
        "threshold_source": "validation",
        "split_hash": split_hash,
        "lock_status": "locked",
        "numeric_features": ["amt"],
        "categorical_features": [],
        "feature_order": ["amt"],
        "input_path": "inputs/transactions.csv",
        "sample_manifest_path": "inputs/fixed_test_manifest.csv",
        "sample_manifest_sha256": sha256_file(sample_path),
        "sample_split": "test",
        "final_test_protocol_approved": True,
        "input_dataset_id": "synthetic_final_fixture_v1",
    }
    config = {"mode": "final", "output_dirs": {"final": "outputs/final"}, "final": bundle}
    return config, split_hash


def test_synthetic_final_e2e_scores_only_fixed_manifest_in_order(tmp_path):
    config, split_hash = _final_fixture(tmp_path)

    validated = validate_final(config, root=tmp_path, expected_split_hash=split_hash)
    assert validated["sample"].trans_num.tolist() == ["test-high", "test-low"]
    assert validated["feature_order"] == ["amt"]

    result = run_demo(config, mode="final", root=tmp_path, expected_split_hash=split_hash)

    predictions = result["predictions"]
    assert predictions.sample_id.tolist() == ["DEMO-0001", "DEMO-0002"]
    assert predictions.amount.tolist() == [1.0, 0.0]
    assert predictions.predicted_label.tolist() == [1, 0]
    assert predictions.alert_status.tolist() == ["FRAUD ALERT", "NO ALERT"]
    assert len(predictions) == 2
    assert "trans_num" not in predictions.columns and "is_fraud" not in predictions.columns
    output_text = (result["run_dir"] / "predictions.csv").read_text(encoding="utf-8")
    assert "test-high" not in output_text and "test-low" not in output_text
    assert "is_fraud" not in output_text
    summary = json.loads((result["run_dir"] / "summary.json").read_text(encoding="utf-8"))
    log = json.loads((result["run_dir"] / "execution.log.json").read_text(encoding="utf-8"))
    assert summary["execution_status"] == log["execution_status"] == "PASS"
    assert summary["input_count"] == summary["output_count"] == 2
    assert log["threshold_source"] == "validation"
    assert "test-high" not in json.dumps(log) and "test-low" not in json.dumps(log)


def test_final_parquet_input_deduplicates_amt_request_and_scores_fixed_manifest(tmp_path):
    config, split_hash = _final_fixture(tmp_path)
    input_csv = tmp_path / config["final"]["input_path"]
    input_parquet = input_csv.with_suffix(".parquet")
    pd.read_csv(input_csv).to_parquet(input_parquet, index=False)
    config["final"]["input_path"] = input_parquet.relative_to(tmp_path).as_posix()

    validated = validate_final(config, root=tmp_path, expected_split_hash=split_hash)
    assert validated["sample"].trans_num.tolist() == ["test-high", "test-low"]
    assert validated["sample"].columns.tolist() == ["trans_num", "amt"]

    result = run_demo(config, mode="final", root=tmp_path, expected_split_hash=split_hash)
    assert result["summary"]["execution_status"] == "PASS"
    assert result["summary"]["input_count"] == result["summary"]["output_count"] == 2
    assert result["predictions"].predicted_label.tolist() == [1, 0]


@pytest.mark.parametrize("field", [
    "experiment_id", "model_id", "feature_set", "strategy", "seed", "split_hash",
    "threshold_rule", "selected_on", "lock_status", "threshold",
])
def test_final_threshold_metadata_requires_every_contract_field(tmp_path, field):
    config, split_hash = _final_fixture(tmp_path)
    threshold_path = tmp_path / config["final"]["threshold_path"]
    threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold.pop(field)
    threshold_path.write_text(json.dumps(threshold), encoding="utf-8")
    config["final"]["threshold_sha256"] = sha256_file(threshold_path)

    with pytest.raises(DemoError):
        validate_final(config, root=tmp_path, expected_split_hash=split_hash)


@pytest.mark.parametrize("field", [
    "experiment_id", "model_id", "feature_set", "features", "strategy", "seed",
    "split_hash", "model_commit", "model_sha256", "lock_status",
])
def test_final_model_metadata_requires_every_contract_field(tmp_path, field):
    config, split_hash = _final_fixture(tmp_path)
    metadata_path = tmp_path / config["final"]["model_metadata_path"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.pop(field)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(DemoError):
        validate_final(config, root=tmp_path, expected_split_hash=split_hash)


@pytest.mark.parametrize("field,value,message", [
    ("strategy", "oversampling", "threshold strategy"),
    ("seed", 7, "threshold seed"),
    ("experiment_id", "different-exp", "threshold experiment_id"),
    ("model_id", "other", "Threshold model or feature set"),
    ("feature_set", "other", "Threshold model or feature set"),
    ("split_hash", "0" * 64, "Threshold split hash"),
    ("selected_on", "test", "selected on validation"),
    ("threshold_rule", ">", "threshold_rule"),
    ("lock_status", "pending", "threshold artifact is not locked"),
])
def test_final_threshold_mismatches_fail_closed_before_inference(tmp_path, monkeypatch, field, value, message):
    config, split_hash = _final_fixture(tmp_path)
    threshold_path = tmp_path / config["final"]["threshold_path"]
    threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold[field] = value
    threshold_path.write_text(json.dumps(threshold), encoding="utf-8")
    config["final"]["threshold_sha256"] = sha256_file(threshold_path)
    predict_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal predict_called
        predict_called = True
        raise AssertionError("prediction must not run for an invalid handoff")

    monkeypatch.setattr("app.offline_demo.predict_score", fail_if_called)
    with pytest.raises(DemoError, match=message):
        run_demo(config, mode="final", root=tmp_path, expected_split_hash=split_hash)
    assert predict_called is False


@pytest.mark.parametrize("field,value,message", [
    ("strategy", "class_weight", "strategy"),
    ("seed", 7, "seed"),
    ("experiment_id", "different-exp", "experiment ID"),
    ("model_id", "other", "Model ID"),
    ("feature_set", "other", "Feature set"),
    ("lock_status", "pending", "model metadata is not locked"),
])
def test_final_model_metadata_mismatch_is_rejected(tmp_path, field, value, message):
    config, split_hash = _final_fixture(tmp_path)
    metadata_path = tmp_path / config["final"]["model_metadata_path"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[field] = value
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(DemoError, match=message):
        validate_final(config, root=tmp_path, expected_split_hash=split_hash)


@pytest.mark.parametrize("mutation,message", [
    ("model_checksum", "Model checksum"),
    ("threshold_checksum", "Threshold checksum"),
    ("protocol", "not been approved"),
    ("manifest_hash", "manifest checksum"),
    ("foreign_id", "outside the canonical test split"),
    ("duplicate_id", "unique test-only"),
    ("missing_artifact", "Required model handoff artifact is missing"),
])
def test_final_handoff_rejects_integrity_and_approval_errors(tmp_path, mutation, message):
    config, split_hash = _final_fixture(tmp_path)
    bundle = config["final"]
    if mutation == "model_checksum":
        bundle["model_sha256"] = "0" * 64
    elif mutation == "threshold_checksum":
        bundle["threshold_sha256"] = "0" * 64
    elif mutation == "protocol":
        bundle["final_test_protocol_approved"] = False
    elif mutation == "missing_artifact":
        (tmp_path / bundle["model_path"]).unlink()
    elif mutation in {"foreign_id", "duplicate_id", "manifest_hash"}:
        manifest_path = tmp_path / bundle["sample_manifest_path"]
        sample = pd.read_csv(manifest_path, dtype={"trans_num": "string", "split": "string"})
        if mutation == "foreign_id":
            sample.loc[0, "trans_num"] = "not-in-test"
        elif mutation == "duplicate_id":
            sample.loc[1, "trans_num"] = sample.loc[0, "trans_num"]
        elif mutation == "manifest_hash":
            sample["fixture_mutation"] = "changed"
        sample.to_csv(manifest_path, index=False)
        if mutation == "foreign_id":
            bundle["sample_manifest_sha256"] = sha256_file(manifest_path)

    with pytest.raises(DemoError, match=message):
        validate_final(config, root=tmp_path, expected_split_hash=split_hash)


@pytest.mark.parametrize("field", [
    "model_id", "experiment_id", "feature_set", "strategy", "seed", "model_path", "model_sha256",
    "model_metadata_path", "model_config_path", "config_sha256", "model_commit", "threshold_path",
    "threshold_sha256", "threshold_rule", "threshold_source", "split_hash", "lock_status",
    "sample_manifest_path", "input_path", "numeric_features", "categorical_features", "feature_order",
    "sample_split", "sample_manifest_sha256", "final_test_protocol_approved",
])
def test_final_config_requires_threshold_experiment_contract(tmp_path, field):
    config, split_hash = _final_fixture(tmp_path)
    config["final"][field] = None

    with pytest.raises(DemoError, match="handoff is incomplete"):
        validate_final(config, root=tmp_path, expected_split_hash=split_hash)


def test_final_config_feature_order_must_match_lists(tmp_path):
    config, split_hash = _final_fixture(tmp_path)
    config["final"]["feature_order"] = ["different"]

    with pytest.raises(DemoError, match="feature order differs"):
        validate_final(config, root=tmp_path, expected_split_hash=split_hash)


@pytest.mark.parametrize("artifact,message", [
    ("model_metadata", "Model metadata must be a JSON object"),
    ("threshold_metadata", "Threshold metadata must be a JSON object"),
    ("model_run_manifest", "Model run manifest must be a JSON object"),
])
def test_final_rejects_malformed_metadata_objects(tmp_path, artifact, message):
    config, split_hash = _final_fixture(tmp_path)
    bundle = config["final"]
    if artifact == "model_metadata":
        (tmp_path / bundle["model_metadata_path"]).write_text("[]", encoding="utf-8")
    elif artifact == "threshold_metadata":
        threshold_path = tmp_path / bundle["threshold_path"]
        threshold_path.write_text("[]", encoding="utf-8")
        bundle["threshold_sha256"] = sha256_file(threshold_path)
    else:
        metadata_path = tmp_path / bundle["model_metadata_path"]
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["models"] = "invalid-manifest"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(DemoError, match=message):
        validate_final(config, root=tmp_path, expected_split_hash=split_hash)


def test_development_threshold_without_final_metadata_still_works(tmp_path):
    root, config = _development_fixture(tmp_path)
    result = run_demo(config, root=root)

    assert result["summary"]["execution_status"] == "PASS"
    assert result["summary"]["input_count"] == 2
