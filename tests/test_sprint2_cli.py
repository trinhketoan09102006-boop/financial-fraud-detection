import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app.cli import (
    status,
    validate_data_artifacts,
)
from app.offline_demo import EXPECTED_SPLIT_HASH, DemoError, sha256_file
from src.data.split import stable_split_hash
from src.features.behavioral import FEATURES


def _write_contract_fixture(root):
    split_rows = {"train": 2, "validation": 1, "test": 1}
    feature_order = ["fixture_numeric", "fixture_category"]
    split_frames = {
        "train": pd.DataFrame({"trans_num": ["tr-1", "tr-2"], "split": ["train", "train"]}),
        "validation": pd.DataFrame({"trans_num": ["va-1"], "split": ["validation"]}),
        "test": pd.DataFrame({"trans_num": ["te-1"], "split": ["test"]}),
    }
    manifest = pd.concat(split_frames.values(), ignore_index=True)
    split_hash = stable_split_hash(manifest)

    (root / "data/processed").mkdir(parents=True)
    (root / "data/splits").mkdir(parents=True)
    behavioral_root = root / "data/features/behavioral_v1"
    behavioral_root.mkdir(parents=True)
    normalized = pd.DataFrame({
        "trans_num": ["tr-1", "tr-2", "va-1", "te-1"],
        "timestamp": pd.date_range("2025-01-01", periods=4),
        "source_dataset": ["synthetic"] * 4,
    })
    pq.write_table(pa.Table.from_pandas(normalized, preserve_index=False), root / "data/processed/transactions.parquet")
    manifest.to_parquet(root / "data/splits/split_manifest.parquet", index=False)
    (root / "data/splits/split_metadata.json").write_text(json.dumps({
        "split_hash": split_hash,
        "rows": split_rows,
        "cutoff_policy": "nearest_row_count",
    }), encoding="utf-8")
    for split, frame in split_frames.items():
        ids = frame["trans_num"].tolist()
        pd.DataFrame({"trans_num": ids, "split": [split] * len(ids)}).to_parquet(
            root / f"data/splits/{split}.parquet", index=False
        )

    outputs = {}
    for split, frame in split_frames.items():
        ids = frame["trans_num"].tolist()
        features = pd.DataFrame({
            "trans_num": pd.Series(ids, dtype="string"),
            "fixture_numeric": pd.Series(range(len(ids)), dtype="int32"),
            "fixture_category": pd.Series(["a"] * len(ids), dtype="string"),
        })
        output = behavioral_root / f"{split}.parquet"
        pq.write_table(pa.Table.from_pandas(features, preserve_index=False), output)
        outputs[split] = {"sha256": sha256_file(output)}
    (behavioral_root / "metadata.json").write_text(json.dumps({
        "split_hash": split_hash,
        "feature_order": feature_order,
        "dtypes": {"trans_num": "string", "fixture_numeric": "int32", "fixture_category": "string"},
        "outputs": outputs,
    }), encoding="utf-8")
    return {
        "root": root,
        "split_hash": split_hash,
        "rows": split_rows,
        "features": feature_order,
    }


def _validate_fixture(contract):
    return validate_data_artifacts(
        contract["root"],
        expected_split_hash=contract["split_hash"],
        expected_rows=contract["rows"],
        expected_normalized_rows=sum(contract["rows"].values()),
        expected_normalized_columns=3,
        expected_behavioral_features=contract["features"],
    )


def test_status_reports_artifact_presence_from_injected_root(tmp_path):
    config = {
        "development": {
            key: f"fixtures/dev/{key}.artifact"
            for key in ("model_path", "model_metadata_path", "threshold_path", "input_path", "sample_manifest_path")
        },
        "final": {"lock_status": "pending", "final_test_protocol_approved": False},
    }
    root = tmp_path
    for value in config["development"].values():
        path = root / value
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic fixture", encoding="utf-8")

    complete = status(config, root=root)
    assert complete["development_demo_configured"] is True
    assert complete["final_demo_ready"] is False
    assert complete["expected_split_hash"] == EXPECTED_SPLIT_HASH

    (root / config["development"]["model_path"]).unlink()
    incomplete = status(config, root=root)
    assert incomplete["development_demo_configured"] is False
    assert incomplete["final_demo_ready"] is False


def test_final_handoff_status_lists_missing_contract_fields_without_artifacts(tmp_path):
    result = status({"final": {"lock_status": "pending"}}, root=tmp_path)
    assert "model_id" in result["final_handoff_missing_fields"]
    assert "threshold_sha256" in result["final_handoff_missing_fields"]
    assert result["final_demo_ready"] is False


def test_validate_reports_fixture_behavioral_features_in_contract_order(tmp_path):
    contract = _write_contract_fixture(tmp_path)

    result = _validate_fixture(contract)

    assert result["data_contract"] == "PASS"
    assert result["normalized_rows"] == 4
    assert result["split_rows"] == contract["rows"]
    assert result["split_hash"] == contract["split_hash"]
    assert result["behavioral_features"] == contract["features"]


@pytest.mark.parametrize("corruption, message", [
    ("manifest_hash", "Split manifest checksum/hash"),
    ("missing_manifest_column", "Split manifest is missing"),
    ("duplicate_manifest_ids", "duplicate transaction IDs"),
    ("feature_order", "Behavioral feature order"),
    ("behavior_metadata_shape", "Behavioral feature metadata must be a JSON object"),
    ("schema", "Behavioral artifact schema"),
    ("dtype", "Behavioral artifact dtype"),
    ("row_count", "Behavioral artifact row count"),
    ("duplicate_ids", "duplicate IDs"),
    ("checksum", "Behavioral artifact checksum"),
])
def test_validate_rejects_corrupt_fixture_contract(tmp_path, corruption, message):
    contract = _write_contract_fixture(tmp_path)
    root = contract["root"]
    metadata_path = root / "data/features/behavioral_v1/metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    test_path = root / "data/features/behavioral_v1/test.parquet"

    if corruption == "manifest_hash":
        manifest_path = root / "data/splits/split_manifest.parquet"
        manifest = pd.read_parquet(manifest_path)
        manifest.loc[0, "trans_num"] = "changed-id"
        manifest.to_parquet(manifest_path, index=False)
    elif corruption == "missing_manifest_column":
        manifest_path = root / "data/splits/split_manifest.parquet"
        pd.DataFrame({"trans_num": ["tr-1"]}).to_parquet(manifest_path, index=False)
    elif corruption == "duplicate_manifest_ids":
        manifest_path = root / "data/splits/split_manifest.parquet"
        manifest = pd.read_parquet(manifest_path)
        manifest.loc[1, "trans_num"] = manifest.loc[0, "trans_num"]
        manifest.to_parquet(manifest_path, index=False)
    elif corruption == "behavior_metadata_shape":
        metadata_path.write_text("[]", encoding="utf-8")
    elif corruption == "feature_order":
        metadata["feature_order"] = list(reversed(metadata["feature_order"]))
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    elif corruption == "schema":
        pd.DataFrame({
            "trans_num": pd.Series(["te-1"], dtype="string"),
            "fixture_numeric": pd.Series([0], dtype="int32"),
        }).to_parquet(test_path, index=False)
        metadata["outputs"]["test"]["sha256"] = sha256_file(test_path)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    elif corruption == "dtype":
        pd.DataFrame({
            "trans_num": pd.Series(["te-1"], dtype="string"),
            "fixture_numeric": pd.Series([0], dtype="int64"),
            "fixture_category": pd.Series(["a"], dtype="string"),
        }).to_parquet(test_path, index=False)
        metadata["outputs"]["test"]["sha256"] = sha256_file(test_path)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    elif corruption == "row_count":
        pd.DataFrame({
            "trans_num": pd.Series(["te-1", "te-2"], dtype="string"),
            "fixture_numeric": pd.Series([0, 1], dtype="int32"),
            "fixture_category": pd.Series(["a", "a"], dtype="string"),
        }).to_parquet(test_path, index=False)
        metadata["outputs"]["test"]["sha256"] = sha256_file(test_path)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    elif corruption == "duplicate_ids":
        train_path = root / "data/features/behavioral_v1/train.parquet"
        pq.write_table(pa.Table.from_pydict({
            "trans_num": pa.array(["tr-1", "tr-1"], type=pa.string()),
            "fixture_numeric": pa.array([0, 1], type=pa.int32()),
            "fixture_category": pa.array(["a", "a"], type=pa.string()),
        }), train_path)
        metadata["outputs"]["train"]["sha256"] = sha256_file(train_path)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    elif corruption == "checksum":
        metadata["outputs"]["test"]["sha256"] = "0" * 64
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(DemoError, match=message):
        _validate_fixture(contract)
