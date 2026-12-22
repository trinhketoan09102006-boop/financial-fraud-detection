"""Guarded offline inference for development and locked final handoffs."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import time
import uuid

import joblib
import numpy as np
import pandas as pd
import yaml

from src.models.predict import predict_score


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SPLIT_HASH = "aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8"


class DemoError(ValueError):
    """Invalid configuration, artifact, or inference input."""


def apply_threshold(scores, threshold: float) -> np.ndarray:
    """Apply the evaluation module's inclusive score >= threshold rule."""
    if isinstance(threshold, bool) or not isinstance(threshold, (float, int)) or not math.isfinite(threshold) or threshold < 0:
        raise DemoError("Threshold must be finite and non-negative.")
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise DemoError("Scores must be finite and in [0, 1].")
    return values >= threshold


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise DemoError(f"Configuration paths must be relative to the repository: {value}")
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise DemoError(f"Configured path escapes the repository: {value}") from exc
    return resolved


def load_config(config_path: str | Path, root: Path = ROOT) -> dict:
    path = resolve_path(root, config_path)
    if not path.is_file():
        raise DemoError(f"Configuration file is missing: {path.relative_to(root)}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise DemoError("Demo config must be a YAML mapping.")
    return payload


def _read_table(path: Path, columns: list[str], root: Path = ROOT) -> pd.DataFrame:
    if not path.is_file():
        raise DemoError(f"Required input is missing: {path.relative_to(root)}")
    requested_columns = list(dict.fromkeys(columns))
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            frame = pd.read_parquet(path, columns=requested_columns)
        elif suffix == ".csv":
            dtype = {column: "string" for column in requested_columns if column != "amt"}
            frame = pd.read_csv(path, usecols=requested_columns, dtype=dtype)
        else:
            raise DemoError(f"Unsupported input format: {suffix}; use CSV or Parquet.")
    except DemoError:
        raise
    except Exception as exc:
        raise DemoError(f"Could not read input table {path.name}: {exc}") from exc
    missing = sorted(set(requested_columns) - set(frame.columns))
    if missing:
        raise DemoError(f"Input is missing required columns: {missing}")
    return frame


def _feature_contract(config: dict) -> tuple[list[str], list[str], list[str]]:
    try:
        numeric = list(config["numeric_features"])
        categorical = list(config["categorical_features"])
    except (KeyError, TypeError) as exc:
        raise DemoError("Config must declare numeric_features and categorical_features.") from exc
    columns = numeric + categorical
    if not columns or len(set(columns)) != len(columns):
        raise DemoError("Feature list is empty or has duplicate columns.")
    forbidden = {"trans_num", "cc_num", "timestamp", "is_fraud", "source_dataset"}
    if set(columns) & forbidden:
        raise DemoError("Feature config includes an ID, target, or metadata field.")
    return numeric, categorical, columns


def _load_model_bundle(bundle: dict, root: Path, *, strict_final: bool = False) -> tuple[object, dict, dict]:
    required = ("model_id", "feature_set", "model_path", "model_metadata_path", "threshold_path")
    missing = [key for key in required if not bundle.get(key)]
    if missing:
        raise DemoError(f"Model handoff is incomplete; missing: {missing}")

    model_path = resolve_path(root, bundle["model_path"])
    metadata_path = resolve_path(root, bundle["model_metadata_path"])
    threshold_path = resolve_path(root, bundle["threshold_path"])
    for path in (model_path, metadata_path, threshold_path):
        if not path.is_file():
            raise DemoError(f"Required model handoff artifact is missing: {path.relative_to(root)}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise DemoError("Model metadata must be a JSON object.")
    actual_threshold_hash = sha256_file(threshold_path)
    expected_threshold_hash = bundle.get("threshold_sha256")
    if strict_final and not expected_threshold_hash:
        raise DemoError("Final threshold checksum is required in the locked handoff.")
    if expected_threshold_hash and actual_threshold_hash != expected_threshold_hash:
        raise DemoError("Threshold checksum does not match the locked handoff.")
    threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
    if not isinstance(threshold, dict):
        raise DemoError("Threshold metadata must be a JSON object.")
    actual_model_hash = sha256_file(model_path)
    expected_model_hash = bundle.get("model_sha256") or metadata.get("model_sha256")
    if not expected_model_hash or actual_model_hash != expected_model_hash:
        raise DemoError("Model checksum is missing or does not match its handoff metadata.")

    model_id = bundle["model_id"]
    model_entries = metadata.get("models") or {}
    if not isinstance(model_entries, dict):
        raise DemoError("Model run manifest must be a JSON object.")
    model_entry = model_entries.get(model_id, {})
    if not isinstance(model_entry, dict):
        raise DemoError("Model run manifest entry must be a JSON object.")
    if model_entry.get("model_sha256") not in (None, actual_model_hash):
        raise DemoError("Model checksum does not match the run manifest entry.")
    if (strict_final and metadata.get("model_id") != model_id) or metadata.get("model_id", model_id) != model_id:
        raise DemoError("Model ID does not match its handoff metadata.")
    if metadata.get("feature_set") != bundle["feature_set"]:
        raise DemoError("Feature set does not match model metadata.")
    if metadata.get("split_hash") != bundle.get("split_hash"):
        raise DemoError("Split hash does not match model metadata.")
    if bundle.get("model_commit") and metadata.get("model_commit", metadata.get("source_commit")) != bundle["model_commit"]:
        raise DemoError("Model commit does not match model metadata.")
    if strict_final and metadata.get("strategy") != bundle.get("strategy"):
        raise DemoError("Final model strategy is absent from or differs from its handoff metadata.")
    if strict_final and metadata.get("seed") != bundle.get("seed"):
        raise DemoError("Final model seed is absent from or differs from its handoff metadata.")
    if strict_final and metadata.get("experiment_id") != bundle.get("experiment_id"):
        raise DemoError("Final model experiment ID is absent from or differs from its handoff metadata.")
    if strict_final and metadata.get("model_commit") != bundle.get("model_commit"):
        raise DemoError("Final model commit is absent from or differs from its handoff metadata.")
    if bundle.get("strategy") is not None and metadata.get("strategy") is not None and metadata["strategy"] != bundle["strategy"]:
        raise DemoError("Model strategy does not match model metadata.")
    if bundle.get("seed") is not None and metadata.get("seed") is not None and metadata["seed"] != bundle["seed"]:
        raise DemoError("Model seed does not match model metadata.")
    if threshold.get("model_id") != model_id or threshold.get("feature_set") != bundle["feature_set"]:
        raise DemoError("Threshold model or feature set does not match the model handoff.")
    if threshold.get("split_hash") != bundle.get("split_hash"):
        raise DemoError("Threshold split hash does not match the model handoff.")
    if threshold.get("selected_on") != "validation":
        raise DemoError("Threshold must have been selected on validation.")
    rule = bundle.get("threshold_rule", ">=")
    if rule != ">=":
        raise DemoError("Only the team's score >= threshold alert rule is supported.")
    if strict_final:
        expected_threshold_fields = {
            "experiment_id": bundle["experiment_id"],
            "model_id": model_id,
            "feature_set": bundle["feature_set"],
            "strategy": bundle["strategy"],
            "seed": bundle["seed"],
            "split_hash": bundle["split_hash"],
            "threshold_rule": bundle["threshold_rule"],
            "selected_on": bundle["threshold_source"],
        }
        for field, expected in expected_threshold_fields.items():
            if field not in threshold:
                raise DemoError(f"Final threshold metadata is missing required field: {field}.")
            if threshold[field] != expected:
                raise DemoError(f"Final threshold {field} does not match the locked model handoff.")
        if bundle["threshold_source"] != "validation":
            raise DemoError("Final threshold source must be validation.")
        if threshold.get("lock_status") != "locked":
            raise DemoError("FINAL E2E NOT VERIFIED: threshold artifact is not locked.")
        metadata_model_hash = metadata.get("model_sha256") or model_entry.get("model_sha256")
        if metadata_model_hash != actual_model_hash:
            raise DemoError("Model metadata must bind the final model artifact checksum.")
        required_model_fields = ("experiment_id", "strategy", "seed", "split_hash", "features", "lock_status", "model_commit")
        missing_metadata = [field for field in required_model_fields if metadata.get(field) is None]
        if missing_metadata:
            raise DemoError(f"Final model metadata is missing required fields: {missing_metadata}.")
        if metadata.get("lock_status") != "locked":
            raise DemoError("FINAL E2E NOT VERIFIED: model metadata is not locked.")
    value = threshold.get("threshold")
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise DemoError("Threshold must be finite and non-negative.")

    model = joblib.load(model_path)
    if list(getattr(model, "feature_names_in_", [])) != list(bundle.get("feature_order", [])):
        raise DemoError("Fitted model feature order does not match the declared handoff order.")
    if list(bundle.get("feature_order", [])) != list(bundle.get("numeric_features", [])) + list(bundle.get("categorical_features", [])):
        raise DemoError("Declared feature order differs from numeric/categorical feature lists.")
    if metadata.get("features") and list(metadata["features"]) != list(bundle["feature_order"]):
        raise DemoError("Feature order does not match the model run manifest.")
    return model, metadata, threshold


def validate_development(config: dict, root: Path = ROOT) -> dict:
    if config.get("mode") != "development":
        raise DemoError("Development validation requires mode: development.")
    bundle = config.get("development", {})
    numeric, categorical, columns = _feature_contract(bundle)
    model, metadata, threshold = _load_model_bundle(bundle, root)
    sample_path = resolve_path(root, bundle.get("sample_manifest_path", ""))
    input_path = resolve_path(root, bundle.get("input_path", ""))
    if not sample_path.is_file() or not input_path.is_file():
        raise DemoError("Development input or fixed sample manifest is missing.")
    manifest = pd.read_csv(sample_path, dtype={"trans_num": "string", "split": "string"})
    if not {"trans_num", "split"}.issubset(manifest.columns):
        raise DemoError("Sample manifest must contain trans_num and split columns.")
    if manifest.trans_num.isna().any() or manifest.trans_num.duplicated().any():
        raise DemoError("Sample manifest contains missing or duplicate transaction IDs.")
    split = bundle.get("sample_split")
    selected_rows = manifest.loc[manifest.split.eq(split)].copy()
    if selected_rows.empty:
        raise DemoError(f"Sample manifest has no rows for split {split!r}.")
    limit = bundle.get("sample_limit")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise DemoError("sample_limit must be a positive integer.")
    selected_rows = selected_rows.iloc[:limit]
    if "scenario" in selected_rows:
        allowed_scenarios = {"normal", "suspicious", "near_threshold"}
        if selected_rows["scenario"].isna().any() or not set(selected_rows["scenario"]) <= allowed_scenarios:
            raise DemoError("Sample manifest has an invalid development scenario.")
    frame = _read_table(input_path, ["trans_num", "amt", *columns], root)
    if frame.trans_num.isna().any() or frame.trans_num.duplicated().any():
        raise DemoError("Input table contains missing or duplicate transaction IDs.")
    sample = selected_rows.merge(
        frame, on="trans_num", how="left", validate="one_to_one", indicator=True
    )
    if not sample._merge.eq("both").all():
        raise DemoError("Fixed sample manifest references rows absent from the input dataset.")
    sample = sample.drop(columns="_merge")
    if sample[columns].isna().all(axis=1).any():
        raise DemoError("A selected sample has no usable model features.")
    if not np.isfinite(sample["amt"].to_numpy(dtype=float)).all():
        raise DemoError("Selected amount values must be finite.")
    return {
        "model": model,
        "metadata": metadata,
        "threshold": threshold,
        "model_path": resolve_path(root, bundle["model_path"]),
        "threshold_path": resolve_path(root, bundle["threshold_path"]),
        "manifest_path": sample_path,
        "input_path": input_path,
        "sample": sample,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "feature_order": columns,
        "manifest_sha256": sha256_file(sample_path),
        "split_context": bundle.get("split_context", "synthetic_validation"),
    }


def validate_final(
    config: dict,
    root: Path = ROOT,
    *,
    expected_split_hash: str = EXPECTED_SPLIT_HASH,
) -> dict:
    bundle = config.get("final", {})
    if not isinstance(bundle, dict):
        raise DemoError("FINAL E2E NOT VERIFIED: final config block must be a mapping.")
    required = (
        "model_id", "experiment_id", "feature_set", "strategy", "seed", "model_path", "model_sha256",
        "model_metadata_path", "threshold_path", "threshold_sha256", "split_hash", "lock_status",
        "model_config_path", "config_sha256", "model_commit",
        "sample_manifest_path", "input_path", "numeric_features", "categorical_features",
        "feature_order", "sample_split", "sample_manifest_sha256", "final_test_protocol_approved",
        "threshold_rule", "threshold_source",
    )
    feature_list_fields = {"numeric_features", "categorical_features"}
    missing = [
        key for key in required
        if bundle.get(key) is None
        or (key not in feature_list_fields and bundle.get(key) in ("", []))
    ]
    if missing:
        raise DemoError(f"FINAL E2E NOT VERIFIED: final model handoff is incomplete: {missing}")
    if bundle.get("lock_status") != "locked":
        raise DemoError("FINAL E2E NOT VERIFIED: model handoff lock_status must be 'locked'.")
    if bundle.get("sample_split") != "test":
        raise DemoError("Final demo requires a fixed test sample manifest.")
    if bundle.get("split_hash") != expected_split_hash:
        raise DemoError("Final handoff split hash differs from the current approved split.")
    if bundle.get("final_test_protocol_approved") is not True:
        raise DemoError("Final test protocol has not been approved by the group.")
    numeric, categorical, columns = _feature_contract(bundle)
    if list(bundle.get("feature_order", [])) != columns:
        raise DemoError("Final feature order differs from the numeric/categorical feature lists.")
    model, metadata, threshold = _load_model_bundle(bundle, root, strict_final=True)
    model_config_path = resolve_path(root, bundle["model_config_path"])
    if not model_config_path.is_file() or sha256_file(model_config_path) != bundle["config_sha256"]:
        raise DemoError("Final model config is missing or its checksum does not match the locked handoff.")
    recorded_config_hash = metadata.get("config_sha256")
    if isinstance(recorded_config_hash, dict):
        recorded_config_hash = recorded_config_hash.get(Path(bundle["model_config_path"]).as_posix())
    if recorded_config_hash != bundle["config_sha256"]:
        raise DemoError("Final model metadata does not record the locked config checksum.")
    if metadata.get("lock_status") != "locked":
        raise DemoError("FINAL E2E NOT VERIFIED: model metadata is not locked.")
    if metadata.get("experiment_id") != bundle.get("experiment_id"):
        raise DemoError("Final experiment ID does not match model metadata.")
    if metadata.get("test_used_for_selection") is not False:
        raise DemoError("Final handoff must explicitly certify that test was not used for selection.")
    if metadata.get("strategy") != bundle.get("strategy") or metadata.get("seed") != bundle.get("seed"):
        raise DemoError("Final model strategy or seed is absent from or differs from model metadata.")
    if list(metadata.get("features", [])) != list(bundle.get("feature_order", [])):
        raise DemoError("Final model metadata must declare the exact fitted feature order.")

    manifest_path = resolve_path(root, bundle["sample_manifest_path"])
    input_path = resolve_path(root, bundle["input_path"])
    if not manifest_path.is_file() or not input_path.is_file():
        raise DemoError("Final input dataset or fixed test sample manifest is missing.")
    manifest = pd.read_csv(manifest_path, dtype={"trans_num": "string", "split": "string"})
    if not {"trans_num", "split"}.issubset(manifest.columns):
        raise DemoError("Final sample manifest must contain trans_num and split columns.")
    if set(manifest.columns) & {"is_fraud", "score", "predicted_label", "model_score"}:
        raise DemoError("Final sample manifest must not contain labels or model outputs.")
    if manifest.trans_num.isna().any() or manifest.trans_num.duplicated().any() or not manifest.split.eq("test").all():
        raise DemoError("Final sample manifest must contain unique test-only transaction IDs.")
    if sha256_file(manifest_path) != bundle["sample_manifest_sha256"]:
        raise DemoError("Final sample manifest checksum differs from the locked handoff.")
    split_manifest_path = resolve_path(root, "data/splits/split_manifest.parquet")
    split_metadata_path = resolve_path(root, "data/splits/split_metadata.json")
    if not split_manifest_path.is_file() or not split_metadata_path.is_file():
        raise DemoError("Canonical split manifest is required before final test inference.")
    from src.data.split import stable_split_hash

    split_metadata = json.loads(split_metadata_path.read_text(encoding="utf-8"))
    split_manifest = pd.read_parquet(split_manifest_path, columns=["trans_num", "split"])
    if split_metadata.get("split_hash") != bundle["split_hash"] or stable_split_hash(split_manifest) != expected_split_hash:
        raise DemoError("Final sample does not match the verified canonical split hash.")
    test_ids = split_manifest.loc[split_manifest.split.eq("test"), ["trans_num"]]
    membership = manifest[["trans_num"]].merge(test_ids, on="trans_num", how="left", indicator=True, validate="one_to_one")
    if not membership._merge.eq("both").all():
        raise DemoError("Final sample manifest contains an ID outside the canonical test split.")
    frame = _read_table(input_path, ["trans_num", "amt", *columns], root)
    sample = manifest[["trans_num"]].merge(frame, on="trans_num", how="left", validate="one_to_one", indicator=True)
    if not sample._merge.eq("both").all():
        raise DemoError("Final sample manifest references missing test rows.")
    if not np.isfinite(sample["amt"].to_numpy(dtype=float)).all():
        raise DemoError("Selected amount values must be finite.")
    return {
        "model": model,
        "metadata": metadata,
        "threshold": threshold,
        "model_path": resolve_path(root, bundle["model_path"]),
        "threshold_path": resolve_path(root, bundle["threshold_path"]),
        "manifest_path": manifest_path,
        "input_path": input_path,
        "sample": sample.drop(columns="_merge"),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "feature_order": columns,
        "manifest_sha256": sha256_file(manifest_path),
        "split_context": "test",
    }


def run_demo(
    config: dict,
    mode: str | None = None,
    root: Path = ROOT,
    *,
    expected_split_hash: str = EXPECTED_SPLIT_HASH,
) -> dict:
    mode = mode or config.get("mode")
    started = time.perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    try:
        if mode == "development":
            prepared = validate_development(config, root)
        elif mode == "final":
            prepared = validate_final(config, root, expected_split_hash=expected_split_hash)
        else:
            raise DemoError("Mode must be development or final.")
    except (DemoError, OSError, ValueError, KeyError) as exc:
        output_dirs = config.get("output_dirs", {})
        default_dir = f"results/sprint2/{mode}" if mode in {"development", "final"} else "results/sprint2/invalid"
        failure_dir = resolve_path(root, output_dirs.get(mode, default_dir)) / run_id
        failure_dir.mkdir(parents=True, exist_ok=False)
        failure_log = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_head(root),
            "working_tree_dirty": _git_dirty(root),
            "python_version": platform.python_version(),
            "mode": mode,
            "model_id": config.get(mode, {}).get("model_id") if mode in {"development", "final"} else None,
            "feature_set": config.get(mode, {}).get("feature_set") if mode in {"development", "final"} else None,
            "execution_seconds": time.perf_counter() - started,
            "input_count": None,
            "output_count": None,
            "execution_status": "BLOCKED" if str(exc).startswith("FINAL E2E NOT VERIFIED") else "FAILED",
            "error": str(exc),
        }
        (failure_dir / "execution.log.json").write_text(json.dumps(failure_log, indent=2), encoding="utf-8")
        raise

    sample = prepared["sample"]
    model = prepared["model"]
    selected = sample[prepared["feature_order"]]
    output_dirs = config.get("output_dirs", {})
    default_dir = config.get("output_dir", "results/sprint2/development") if mode == "development" else "results/sprint2/final"
    output_root = resolve_path(root, output_dirs.get(mode, default_dir))
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    inference_started = time.perf_counter()
    try:
        scores = predict_score(model, selected)
        threshold_value = float(prepared["threshold"]["threshold"])
        alerts = apply_threshold(scores, threshold_value)
    except Exception as exc:
        failure_log = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": _git_head(root),
            "working_tree_dirty": _git_dirty(root),
            "python_version": platform.python_version(),
            "mode": mode,
            "model_id": config[mode]["model_id"],
            "feature_set": config[mode]["feature_set"],
            "input_count": len(sample),
            "output_count": 0,
            "execution_seconds": time.perf_counter() - started,
            "execution_status": "FAILED",
            "error": f"{type(exc).__name__}: {exc}",
        }
        (run_dir / "execution.log.json").write_text(json.dumps(failure_log, indent=2), encoding="utf-8")
        raise DemoError(f"Inference failed ({type(exc).__name__}): {exc}") from exc
    inference_seconds = time.perf_counter() - inference_started
    sample_ids = [f"DEMO-{index:04d}" for index in range(1, len(sample) + 1)]
    predictions = pd.DataFrame({
        "sample_id": sample_ids,
        "amount": sample["amt"].to_numpy(dtype=float),
        "model_id": config[mode]["model_id"],
        "feature_set": config[mode]["feature_set"],
        "score": scores,
        "threshold": threshold_value,
        "predicted_label": alerts.astype("int8"),
        "alert_status": np.where(alerts, "FRAUD ALERT", "NO ALERT"),
        "split_context": prepared["split_context"],
    })
    if "scenario" in sample:
        predictions.insert(1, "scenario", sample["scenario"].to_numpy())
    transaction_details = pd.DataFrame({"sample_id": sample_ids})
    if "scenario" in sample:
        transaction_details["scenario"] = sample["scenario"].to_numpy()
    transaction_details = pd.concat(
        [transaction_details, sample[prepared["feature_order"]].reset_index(drop=True)],
        axis=1,
    )
    predictions_path = run_dir / "predictions.csv"
    predictions.to_csv(predictions_path, index=False, float_format="%.12g")
    summary = {
        "mode": mode,
        "mode_label": config[mode].get("label", "FINAL MODE" if mode == "final" else "DEVELOPMENT MODE - NOT FINAL MODEL"),
        "run_id": run_id,
        "model_id": config[mode]["model_id"],
        "feature_set": config[mode]["feature_set"],
        "threshold": threshold_value,
        "threshold_rule": ">=",
        "split_hash": config[mode].get("split_hash"),
        "sample_manifest_id": prepared["manifest_sha256"],
        "input_dataset_id": config[mode].get("input_dataset_id", prepared["metadata"].get("dataset_id")),
        "input_count": len(sample),
        "output_count": len(predictions),
        "alert_count": int(alerts.sum()),
        "no_alert_count": int((~alerts).sum()),
        "alert_rate": float(alerts.mean()),
        "execution_seconds": time.perf_counter() - started,
        "inference_seconds": inference_seconds,
        "score_semantics": "model score; not calibrated probability",
        "predictions_path": predictions_path.relative_to(root).as_posix(),
        "execution_status": "PASS",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    execution_log = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(root),
        "working_tree_dirty": _git_dirty(root),
        "python_version": platform.python_version(),
        "environment": prepared["metadata"].get("packages"),
        "input_dataset_id": summary["input_dataset_id"],
        "model_training_dataset_id": prepared["metadata"].get("dataset_id"),
        "mode": mode,
        "model_id": summary["model_id"],
        "feature_set": summary["feature_set"],
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest(),
        "input_count": summary["input_count"],
        "output_count": summary["output_count"],
        "threshold": threshold_value,
        "threshold_rule": ">=",
        "threshold_source": prepared["threshold"].get("selected_on"),
        "strategy": config[mode].get("strategy", prepared["metadata"].get("strategy")),
        "seed": prepared["metadata"].get("seed"),
        "feature_columns": prepared["feature_order"],
        "split_hash": summary["split_hash"],
        "sample_manifest_sha256": prepared["manifest_sha256"],
        "input_sha256": sha256_file(prepared["input_path"]),
        "raw_checksums": prepared["metadata"].get("raw_checksums"),
        "model_commit": prepared["metadata"].get("model_commit", prepared["metadata"].get("source_commit")),
        "artifact_checksums": {
            "model": sha256_file(prepared["model_path"]),
            "threshold": sha256_file(prepared["threshold_path"]),
            "input": sha256_file(prepared["input_path"]),
            "sample_manifest": prepared["manifest_sha256"],
            "predictions": sha256_file(predictions_path),
        },
        "artifact_paths": {
            "model": prepared["model_path"].relative_to(root).as_posix(),
            "threshold": prepared["threshold_path"].relative_to(root).as_posix(),
            "input": prepared["input_path"].relative_to(root).as_posix(),
            "sample_manifest": prepared["manifest_path"].relative_to(root).as_posix(),
            "predictions": predictions_path.relative_to(root).as_posix(),
        },
        "inference_seconds": inference_seconds,
        "execution_status": "PASS",
        "error": None,
    }
    (run_dir / "execution.log.json").write_text(json.dumps(execution_log, indent=2), encoding="utf-8")
    return {
        "summary": summary,
        "predictions": predictions,
        "transaction_details": transaction_details,
        "run_dir": run_dir,
    }


def _git_head(root: Path) -> str | None:
    import subprocess

    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _git_dirty(root: Path) -> bool | None:
    import subprocess

    result = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=False)
    return bool(result.stdout.strip()) if result.returncode == 0 else None
