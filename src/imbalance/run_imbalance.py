"""CLI runner for imbalance handling experiments (pilot and E7-E10)."""

import argparse
import hashlib
from importlib.metadata import version
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score

from app.cli import validate_data_artifacts
from src.data.split import stable_split_hash
from src.features.behavioral import FEATURES, build_behavioral_features
from src.features.sprint2_integration import prepare_split
from src.models.predict import prediction_frame
from src.models.preprocessing import load_feature_columns
from src.models.train import load_model_config

from .strategies import DEFAULT_IMBALANCE_CONFIG, load_imbalance_config
from .trainer import train_with_imbalance

ROOT = Path(__file__).resolve().parents[2]

EXPECTED_SPLIT_HASH = (
    "aabb7d14153b48bc353dc84d25b624cce"
    "1b74f321edb74edfc6138ba08faf5b8"
)
EXPECTED_ROWS = {"train": 1037340, "validation": 259335}
EXPECTED_FRAUD = {"train": 5968, "validation": 1538}

BEHAVIORAL_EXPERIMENT_IDS = {
    "undersampling": "E7",
    "oversampling": "E8",
    "class_weight": "E9",
}


def sha256_file(path):
    """Calculate SHA-256 without loading the whole file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path):
    """Return a repo-relative POSIX path when inside ROOT, else POSIX path."""
    resolved = Path(path).resolve()
    root_resolved = ROOT.resolve()
    if resolved.is_relative_to(root_resolved):
        return resolved.relative_to(root_resolved).as_posix()
    return resolved.as_posix()


def get_commit_hash():
    """Return current git HEAD commit hash, or 'unknown' outside a git repo."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def _resolve_feature_schema(feature_set):
    """Resolve numeric/categorical feature lists and model config path."""
    base_numeric, categorical = load_feature_columns()
    if feature_set == "baseline_v1":
        return base_numeric, categorical, ROOT / "configs" / "models" / "baseline.yaml"
    if feature_set == "behavioral_v1":
        return (
            base_numeric + list(FEATURES),
            categorical,
            ROOT / "configs" / "models" / "behavioral.yaml",
        )
    raise ValueError(f"Unknown feature_set: {feature_set}")


def _resolve_experiment_id(dataset, feature_set, strategy):
    """Map dataset, feature_set, and strategy to Sprint 2 experiment ID."""
    if dataset == "mock":
        return "PILOT"
    if feature_set == "baseline_v1":
        return "E10"
    if feature_set == "behavioral_v1":
        if strategy in BEHAVIORAL_EXPERIMENT_IDS:
            return BEHAVIORAL_EXPERIMENT_IDS[strategy]
        if strategy == "none":
            return "E6"
    raise ValueError(f"Unsupported experiment mapping: {feature_set}/{strategy}")


def _validate_splits(train_df, val_df, features, manifest=None, expected_hash=None):
    """Validate schema, IDs, labels, temporal order, and manifest consistency."""
    required = set(features + ["trans_num", "timestamp", "is_fraud"])

    for name, frame in (("train", train_df), ("validation", val_df)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {missing}")
        if frame["trans_num"].isna().any():
            raise ValueError(f"{name} has missing IDs")
        if frame["trans_num"].duplicated().any():
            raise ValueError(f"{name} has duplicate IDs")
        if not set(frame["is_fraud"].unique()) <= {0, 1}:
            raise ValueError(f"{name} has invalid labels")

    train_ts = pd.to_datetime(train_df["timestamp"])
    val_ts = pd.to_datetime(val_df["timestamp"])
    if not (train_ts.max() < val_ts.min()):
        raise ValueError("Temporal split overlap detected")

    if set(train_df["trans_num"]) & set(val_df["trans_num"]):
        raise ValueError("Train/validation ID overlap")

    if manifest is not None:
        if expected_hash is not None:
            actual_hash = stable_split_hash(manifest)
            if actual_hash != expected_hash:
                raise ValueError(
                    "Split hash mismatch: manifest and metadata are inconsistent."
                )
        expected = manifest.set_index("trans_num")["split"]
        for name, ids in (("train", train_df["trans_num"]), ("validation", val_df["trans_num"])):
            if not expected.reindex(ids).eq(name).all():
                raise ValueError(f"{name} manifest mismatch")


def _load_mock_dataset(data_dir, feature_set):
    """Load mock train/validation splits and compute behavioral features if needed."""
    tx_path = data_dir / "mock_transactions.csv"
    manifest_path = data_dir / "mock_split_manifest.csv"
    if not tx_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Missing mock data files in {data_dir}")

    data = pd.read_csv(tx_path, dtype={"trans_num": str, "cc_num": str})
    manifest = pd.read_csv(manifest_path, dtype={"trans_num": str, "split": str})

    if feature_set == "behavioral_v1" and not set(FEATURES).issubset(data.columns):
        tx_for_beh = data[["trans_num", "cc_num", "timestamp", "amt", "merchant", "category"]].copy()
        tx_for_beh["timestamp"] = pd.to_datetime(tx_for_beh["timestamp"]).astype("datetime64[ns]")
        tx_for_beh["merchant"] = tx_for_beh["merchant"].astype(str)
        tx_for_beh["category"] = tx_for_beh["category"].astype(str)
        behavioral = build_behavioral_features(tx_for_beh, manifest)
        data = data.merge(behavioral, on="trans_num", how="left", validate="one_to_one")

    df = data.merge(manifest, on="trans_num", how="left", validate="one_to_one")
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    return train_df, val_df, manifest, stable_split_hash(manifest)


def _load_sparkov_dataset(feature_set):
    """Validate Sparkov data contracts and load baseline or behavioral splits."""
    contract = validate_data_artifacts(ROOT)
    if contract.get("data_contract") != "PASS":
        raise ValueError("Data contract validation failed.")
    if feature_set == "behavioral_v1" and contract.get("behavioral_checksums") != "PASS":
        raise ValueError("Behavioral checksum validation failed.")

    split_dir = ROOT / "data" / "splits"
    manifest = pd.read_parquet(split_dir / "split_manifest.parquet")
    split_metadata = json.loads(
        (split_dir / "split_metadata.json").read_text(encoding="utf-8")
    )
    split_hash = stable_split_hash(manifest)
    if not (split_hash == split_metadata["split_hash"] == EXPECTED_SPLIT_HASH):
        raise ValueError("Approved split hash mismatch.")

    if feature_set == "baseline_v1":
        train_df = pd.read_parquet(split_dir / "train.parquet")
        val_df = pd.read_parquet(split_dir / "validation.parquet")
    elif feature_set == "behavioral_v1":
        transactions = pd.read_parquet(ROOT / "data" / "processed" / "transactions.parquet")
        tx_timestamps = transactions.set_index("trans_num")["timestamp"]
        feature_dir = ROOT / "data" / "features" / "behavioral_v1"

        splits = {}
        for split in ("train", "validation"):
            features = pd.read_parquet(feature_dir / f"{split}.parquet")
            X, y, ids = prepare_split(transactions, manifest, features, split)
            frame = X.copy()
            frame["trans_num"] = ids
            frame["is_fraud"] = y.astype(int)
            frame["timestamp"] = tx_timestamps.reindex(ids).to_numpy()
            splits[split] = frame
        train_df = splits["train"]
        val_df = splits["validation"]
    else:
        raise ValueError(f"Unknown feature_set: {feature_set}")

    if len(train_df) != EXPECTED_ROWS["train"] or len(val_df) != EXPECTED_ROWS["validation"]:
        raise ValueError(
            f"Unexpected Sparkov row counts: train={len(train_df)}, validation={len(val_df)}"
        )
    train_fraud = int(train_df["is_fraud"].sum())
    val_fraud = int(val_df["is_fraud"].sum())
    if train_fraud != EXPECTED_FRAUD["train"] or val_fraud != EXPECTED_FRAUD["validation"]:
        raise ValueError(
            f"Unexpected Sparkov fraud counts: train={train_fraud}, validation={val_fraud}"
        )

    return train_df, val_df, manifest, split_hash


def _load_dataset(dataset, data_dir, feature_set="baseline_v1"):
    """Load train/validation DataFrames and split_hash for mock or sparkov."""
    if dataset == "mock":
        return _load_mock_dataset(data_dir, feature_set)
    if dataset == "sparkov":
        return _load_sparkov_dataset(feature_set)
    raise ValueError(f"Unknown dataset: {dataset}")


def _build_parser():
    parser = argparse.ArgumentParser(description="Run imbalance experiments.")
    parser.add_argument("--dataset", choices=["sparkov", "mock"], default="sparkov")
    parser.add_argument(
        "--feature-set",
        choices=["baseline_v1", "behavioral_v1"],
        default="behavioral_v1",
    )
    parser.add_argument("--model-id", choices=["lr", "rf", "lgbm"], default="lgbm")
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=["none", "undersampling", "oversampling", "class_weight"],
        default=["undersampling", "oversampling", "class_weight"],
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    save_group = parser.add_mutually_exclusive_group()
    save_group.add_argument(
        "--save-models",
        dest="save_models",
        action="store_true",
        default=None,
        help="Save fitted .joblib pipelines (default: enabled for sparkov).",
    )
    save_group.add_argument(
        "--no-save-models",
        dest="save_models",
        action="store_false",
        help="Do not save fitted .joblib pipelines (default: disabled for mock).",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate schema, data contract, and split hash without training.",
    )
    return parser


def run():
    args = _build_parser().parse_args()

    data_dir = args.data_dir or (
        ROOT / "data" / ("samples" if args.dataset == "mock" else "splits")
    )
    output_dir = args.output_dir or (
        ROOT / "results" / "imbalance" / args.dataset / args.feature_set
    )
    artifact_dir = args.artifact_dir or (
        ROOT / "artifacts" / "models" / "imbalance" / args.dataset / args.feature_set
    )
    save_models = (args.dataset == "sparkov") if args.save_models is None else args.save_models

    imb_cfg = load_imbalance_config(DEFAULT_IMBALANCE_CONFIG)
    seed = args.seed if args.seed is not None else imb_cfg.get("seed", 42)
    commit_hash = get_commit_hash()

    numeric, categorical, model_config_path = _resolve_feature_schema(args.feature_set)
    load_model_config(model_config_path)
    features = numeric + categorical

    train_df, val_df, manifest, split_hash = _load_dataset(
        args.dataset,
        data_dir,
        feature_set=args.feature_set,
    )
    _validate_splits(
        train_df,
        val_df,
        features,
        manifest=manifest,
        expected_hash=split_hash,
    )

    if args.check_only:
        print("IMBALANCE DATA CHECK: PASS", flush=True)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if save_models:
        artifact_dir.mkdir(parents=True, exist_ok=True)

    X_train = train_df[features].copy()
    y_train = train_df["is_fraud"].astype(int)
    X_val = val_df[features].copy()
    y_val = val_df["is_fraud"].astype(int)
    val_ids = val_df["trans_num"].reset_index(drop=True)

    for col in categorical:
        X_train[col] = X_train[col].astype(object).fillna("__MISSING__")
        X_val[col] = X_val[col].astype(object).fillna("__MISSING__")

    model_config_sha256 = sha256_file(model_config_path)
    imbalance_config_sha256 = sha256_file(DEFAULT_IMBALANCE_CONFIG)

    metrics_rows = []
    sample_rows = []
    model_records = {}

    for strategy in args.strategies:
        experiment_id = _resolve_experiment_id(args.dataset, args.feature_set, strategy)
        print(
            f"Running {experiment_id} ({args.model_id}, feature_set={args.feature_set}, "
            f"strategy={strategy}) ...",
            flush=True,
        )
        pipeline, elapsed, stats = train_with_imbalance(
            {
                "model_id": args.model_id,
                "strategy": strategy,
                "seed": seed,
                "model_config_path": model_config_path,
                "numeric_features": numeric,
                "categorical_features": categorical,
            },
            X_train,
            y_train,
        )

        # Evaluate on untouched natural validation split.
        predictions = prediction_frame(
            pipeline,
            X_val,
            val_ids,
            args.model_id,
            "validation",
        )
        if not predictions["trans_num"].astype("string").equals(val_ids.astype("string")):
            raise ValueError("Prediction ID alignment mismatch.")

        ap = float(average_precision_score(y_val, predictions["score"]))

        prediction_path = output_dir / f"{args.model_id}_{strategy}_predictions.csv"
        predictions.to_csv(prediction_path, index=False)

        model_path_str = None
        model_sha = None
        if save_models:
            model_path = artifact_dir / f"{args.model_id}_{strategy}.joblib"
            joblib.dump(pipeline, model_path)
            model_path_str = _display_path(model_path)
            model_sha = sha256_file(model_path)

        transformed_features = (
            pipeline.named_steps["preprocessor"]
            .get_feature_names_out()
            .tolist()
        )

        sample_rows.append({
            "experiment_id": experiment_id,
            "model_id": args.model_id,
            "strategy": strategy,
            **stats,
        })

        record = {
            "experiment_id": experiment_id,
            "model_id": args.model_id,
            "average_precision": ap,
            "train_seconds": float(elapsed),
            "seed": seed,
            "feature_set": args.feature_set,
            "strategy": strategy,
            "split_hash": split_hash,
            "commit_hash": commit_hash,
            "train_rows": len(train_df),
            "validation_rows": len(val_df),
            "resampled_train_rows": stats["after_total"],
        }
        metrics_rows.append(record)

        model_records[f"{args.model_id}_{strategy}"] = {
            **record,
            "model_path": model_path_str,
            "model_sha256": model_sha,
            "prediction_file": prediction_path.name,
            "prediction_sha256": sha256_file(prediction_path),
            "config_sha256": model_config_sha256,
            "imbalance_config_sha256": imbalance_config_sha256,
            "transformed_feature_names": transformed_features,
            "transformed_feature_count": len(transformed_features),
        }

        print(
            f"{experiment_id} ({args.model_id}/{strategy}): AP={ap:.5f}, "
            f"train={stats['after_total']} rows, time={elapsed:.2f}s",
            flush=True,
        )

    sample_counts_path = output_dir / "sample_counts.csv"
    metrics_path = output_dir / "metrics.csv"
    pd.DataFrame(sample_rows).to_csv(sample_counts_path, index=False)
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)

    metadata = {
        "status": "completed",
        "dataset": args.dataset,
        "feature_set": args.feature_set,
        "model_id": args.model_id,
        "strategies": list(args.strategies),
        "seed": seed,
        "evaluation_split": "validation",
        "primary_metric": "average_precision",
        "split_hash": split_hash,
        "commit_hash": commit_hash,
        "model_config_path": _display_path(model_config_path),
        "model_config_sha256": model_config_sha256,
        "imbalance_config_path": _display_path(DEFAULT_IMBALANCE_CONFIG),
        "imbalance_config_sha256": imbalance_config_sha256,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "feature_order": features,
        "feature_count": len(features),
        "train_rows": len(X_train),
        "validation_rows": len(X_val),
        "train_fraud": int(y_train.sum()),
        "validation_fraud": int(y_val.sum()),
        "test_used_for_model_selection": False,
        "metrics_sha256": sha256_file(metrics_path),
        "sample_counts_sha256": sha256_file(sample_counts_path),
        "versions": {
            "python": sys.version.split()[0],
            "pandas": version("pandas"),
            "numpy": version("numpy"),
            "pyarrow": version("pyarrow"),
            "scikit-learn": version("scikit-learn"),
            "lightgbm": version("lightgbm"),
            "imbalanced-learn": version("imbalanced-learn"),
            "joblib": version("joblib"),
        },
        "models": model_records,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(f"IMBALANCE RUN COMPLETED -> {output_dir}")


if __name__ == "__main__":
    run()
