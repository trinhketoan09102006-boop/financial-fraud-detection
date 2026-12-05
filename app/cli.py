"""System status, contract validation, smoke testing, and offline demo CLI."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import tempfile

import pandas as pd
import pyarrow.parquet as pq

from app.offline_demo import (
    DemoError,
    EXPECTED_SPLIT_HASH,
    ROOT,
    load_config,
    run_demo,
    sha256_file,
    validate_development,
    validate_final,
)
from src.data.split import stable_split_hash


DATA_FILES = (
    "data/raw/fraudTrain.csv",
    "data/raw/fraudTest.csv",
    "data/processed/transactions.parquet",
    "data/splits/train.parquet",
    "data/splits/validation.parquet",
    "data/splits/test.parquet",
    "data/splits/split_manifest.parquet",
    "data/splits/split_metadata.json",
)
BEHAVIORAL_FILES = (
    "data/features/behavioral_v1/train.parquet",
    "data/features/behavioral_v1/validation.parquet",
    "data/features/behavioral_v1/test.parquet",
    "data/features/behavioral_v1/metadata.json",
)


def _rel(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise DemoError(f"Absolute paths are not portable: {value}")
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise DemoError(f"Path escapes repository: {value}") from exc
    return resolved


def _artifact_rows(root: Path, paths: tuple[str, ...]) -> dict:
    return {name: {"exists": (root / name).is_file(), "path": name} for name in paths}


def status(config: dict, root: Path = ROOT) -> dict:
    data = _artifact_rows(root, DATA_FILES)
    behavioral = _artifact_rows(root, BEHAVIORAL_FILES)
    dev = config.get("development", {})
    dev_paths = [dev.get(key, "") for key in ("model_path", "model_metadata_path", "threshold_path", "input_path", "sample_manifest_path")]
    dev_files = {value: bool(value) and _rel(root, value).is_file() for value in dev_paths}
    final = config.get("final", {})
    final_paths = [final.get(key) for key in ("model_path", "model_metadata_path", "model_config_path", "threshold_path", "input_path", "sample_manifest_path")]
    final_missing = [key for key in ("model_id", "experiment_id", "feature_set", "strategy", "seed", "model_path", "model_sha256", "model_metadata_path", "model_config_path", "config_sha256", "model_commit", "threshold_path", "split_hash", "lock_status", "sample_manifest_path", "sample_manifest_sha256", "input_path", "numeric_features", "categorical_features", "feature_order", "sample_split", "final_test_protocol_approved") if final.get(key) in (None, "", [])]
    if final.get("final_test_protocol_approved") is not True:
        final_missing.append("final_test_protocol_approved (group approval required)")
    if final.get("lock_status") != "locked":
        final_missing.append("lock_status=locked")
    final_missing_files = [value for value in final_paths if value and not _rel(root, value).is_file()]
    return {
        "repository": str(root),
        "data_artifacts": data,
        "behavioral_artifacts": behavioral,
        "evaluation_artifacts": _artifact_rows(root, (
            "results/baseline/sparkov/metrics.csv",
            "results/evaluation/sparkov/validation/validation_metrics.csv",
            "results/evaluation/sparkov/validation/thresholds/lgbm.json",
        )),
        "development_artifacts": dev_files,
        "development_demo_configured": all(dev_files.values()),
        "final_demo_ready": not final_missing and not final_missing_files and final.get("lock_status") == "locked",
        "final_handoff_missing_fields": final_missing,
        "final_handoff_missing_files": final_missing_files,
        "expected_split_hash": EXPECTED_SPLIT_HASH,
        "note": "Baseline development demo is not a final model; final mode never falls back to baseline.",
    }


def validate_data_artifacts(root: Path = ROOT) -> dict:
    missing = [name for name in (*DATA_FILES[2:], *BEHAVIORAL_FILES) if not (root / name).is_file()]
    if missing:
        raise DemoError(f"Required local data/feature artifacts are missing: {missing}")

    metadata = json.loads((root / "data/splits/split_metadata.json").read_text(encoding="utf-8"))
    if metadata.get("split_hash") != EXPECTED_SPLIT_HASH:
        raise DemoError("Split metadata hash differs from the approved nearest_row_count hash.")
    manifest = pd.read_parquet(root / "data/splits/split_manifest.parquet")
    actual_hash = stable_split_hash(manifest)
    if actual_hash != metadata["split_hash"]:
        raise DemoError("Split manifest checksum/hash validation failed.")
    expected_rows = {"train": 1037340, "validation": 259335, "test": 555719}
    if metadata.get("rows") != expected_rows:
        raise DemoError("Split metadata row counts differ from the handoff contract.")
    if not {"trans_num", "split"}.issubset(manifest.columns):
        raise DemoError("Split manifest is missing trans_num or split.")
    if manifest.trans_num.isna().any() or manifest.trans_num.duplicated().any():
        raise DemoError("Split manifest contains missing or duplicate transaction IDs.")
    if manifest.split.value_counts().to_dict() != expected_rows:
        raise DemoError("Split manifest rows do not match the declared split counts.")

    normalized_path = root / "data/processed/transactions.parquet"
    normalized_schema = pq.read_schema(normalized_path)
    if len(normalized_schema) != 25 or "unix_time" in normalized_schema.names:
        raise DemoError("Normalized Parquet schema does not match the declared data contract.")
    if pq.ParquetFile(normalized_path).metadata.num_rows != 1852394:
        raise DemoError("Normalized Parquet row count differs from the data contract.")
    import pyarrow as pa

    if normalized_schema.field("trans_num").type != pa.string():
        raise DemoError("Normalized transaction ID must use Arrow string.")
    if normalized_schema.field("timestamp").type != pa.timestamp("ns"):
        raise DemoError("Canonical timestamp must use timezone-naive Arrow timestamp[ns].")
    for split, count in expected_rows.items():
        if pq.ParquetFile(root / f"data/splits/{split}.parquet").metadata.num_rows != count:
            raise DemoError(f"Split Parquet row count mismatch for {split}.")
    behavior_meta = json.loads((root / BEHAVIORAL_FILES[-1]).read_text(encoding="utf-8"))
    if behavior_meta.get("split_hash") != EXPECTED_SPLIT_HASH:
        raise DemoError("Behavioral feature metadata has a different split hash.")
    feature_columns = list(behavior_meta.get("feature_order", []))
    if len(feature_columns) != 10 or len(set(feature_columns)) != 10:
        raise DemoError("Behavioral feature order must contain ten unique columns.")
    from src.features.behavioral import FEATURES

    if feature_columns != FEATURES:
        raise DemoError("Behavioral feature order differs from the implementation contract.")
    expected_behavior_rows = expected_rows
    for split in ("train", "validation", "test"):
        path = root / f"data/features/behavioral_v1/{split}.parquet"
        if pq.ParquetFile(path).metadata.num_rows != expected_behavior_rows[split]:
            raise DemoError(f"Behavioral artifact row count mismatch for {split}.")
        schema = pq.read_schema(path)
        if schema.names != ["trans_num", *feature_columns]:
            raise DemoError(f"Behavioral artifact schema mismatch for {split}.")
        expected_sha = behavior_meta.get("outputs", {}).get(split, {}).get("sha256")
        if not expected_sha or sha256_file(path) != expected_sha:
            raise DemoError(f"Behavioral artifact checksum mismatch for {split}.")
    return {
        "data_contract": "PASS",
        "normalized_rows": 1852394,
        "normalized_columns": 25,
        "split_hash": actual_hash,
        "split_rows": expected_rows,
        "behavioral_features": feature_columns,
        "behavioral_checksums": "PASS",
    }


def verify_environment(root: Path = ROOT) -> dict:
    package_names = {
        "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
        "scipy": "scipy", "scikit-learn": "scikit-learn", "lightgbm": "lightgbm",
        "imbalanced-learn": "imbalanced-learn", "joblib": "joblib", "PyYAML": "PyYAML",
    }
    packages = {}
    missing = []
    for import_name, dist_name in package_names.items():
        try:
            packages[dist_name] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(dist_name)
    candidates = [root / "app", root / "configs" / "demo.yaml", root / "src"]
    absolute_windows_paths = []
    for candidate in candidates:
        files = [candidate] if candidate.is_file() else candidate.rglob("*.py") if candidate.is_dir() else []
        for path in files:
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if re.search(r"[A-Za-z]:\\Users\\[^\\]+\\", text):
                absolute_windows_paths.append(path.relative_to(root).as_posix())
    return {
        "python": sys.version.split()[0],
        "packages": packages,
        "missing_packages": missing,
        "absolute_user_paths_found": sorted(set(absolute_windows_paths)),
        "offline_capable": True,
        "status": "PASS" if not missing and not absolute_windows_paths else "PARTIAL",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "validate", "smoke-test", "verify-environment"):
        sub.add_parser(name)
    demo_parser = sub.add_parser("demo")
    demo_parser.add_argument("--config", default="configs/demo.yaml")
    demo_parser.add_argument("--mode", choices=("development", "final"))
    validate_parser = parser._subparsers._group_actions[0].choices["validate"]
    validate_parser.add_argument("--mode", choices=("development", "final"), default="development")
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            result = status(load_config("configs/demo.yaml"))
        elif args.command == "validate":
            config = load_config("configs/demo.yaml")
            result = validate_data_artifacts()
            if args.mode == "development":
                prepared = validate_development(config)
                result["development_model_threshold_contract"] = "PASS"
                result["development_sample_count"] = len(prepared["sample"])
            else:
                validate_final(config)
                result["final_model_contract"] = "PASS"
        elif args.command == "smoke-test":
            import pytest

            # Keep pytest's tmp_path and cache off user-profile folders whose
            # ACLs can differ across Windows/sandbox accounts. A unique
            # repository-local directory also prevents concurrent runs from
            # clearing each other's basetemp.
            temp_parent = ROOT / "data" / "processed" / ".pytest-tmp"
            temp_parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="cli-smoke-", dir=temp_parent) as basetemp:
                return int(pytest.main([
                    "-q", "-rs",
                    f"--basetemp={basetemp}",
                    "tests/test_sprint1_integration_smoke.py",
                ]))
        elif args.command == "verify-environment":
            result = verify_environment()
            if result["status"] != "PASS":
                print(json.dumps(result, indent=2))
                return 2
        elif args.command == "demo":
            config = load_config(args.config)
            result = run_demo(config, args.mode)
            print(result["summary"]["mode_label"])
            print("Fraud scores are model scores, not calibrated probabilities.")
            print(result["predictions"].to_string(index=False))
            print(json.dumps(result["summary"], indent=2))
            return 0
        else:
            parser.error("Unsupported command.")
            return 2
        print(json.dumps(result, indent=2))
        return 0
    except (DemoError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
