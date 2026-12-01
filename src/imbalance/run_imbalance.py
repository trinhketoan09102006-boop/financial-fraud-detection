"""CLI runner for imbalance handling experiments (pilot and E7-E10)."""

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.split import stable_split_hash
from src.models.predict import prediction_frame
from src.models.preprocessing import load_feature_columns

from .strategies import DEFAULT_IMBALANCE_CONFIG, load_imbalance_config
from .trainer import train_with_imbalance

ROOT = Path(__file__).resolve().parents[2]


def get_commit_hash():
    """Return current git HEAD commit hash."""
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()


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


def _load_dataset(dataset, data_dir):
    """Load train/validation DataFrames and split_hash for mock or sparkov."""
    if dataset == "mock":
        tx_path = data_dir / "mock_transactions.csv"
        manifest_path = data_dir / "mock_split_manifest.csv"
        if not tx_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Missing mock data files in {data_dir}")

        data = pd.read_csv(tx_path, dtype={"trans_num": str})
        manifest = pd.read_csv(manifest_path, dtype={"trans_num": str})
        df = data.merge(manifest, on="trans_num", how="left", validate="one_to_one")
        train_df = df[df["split"] == "train"].copy()
        val_df = df[df["split"] == "validation"].copy()
        return train_df, val_df, manifest, stable_split_hash(manifest)

    train_path = data_dir / "train.parquet"
    val_path = data_dir / "validation.parquet"
    manifest_path = data_dir / "split_manifest.parquet"
    metadata_path = data_dir / "split_metadata.json"

    for path in (train_path, val_path, manifest_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Ask Toan for validated Sparkov splits."
            )

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    manifest = pd.read_parquet(manifest_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return train_df, val_df, manifest, metadata["split_hash"]


def run():
    parser = argparse.ArgumentParser(description="Run imbalance experiments.")
    parser.add_argument("--dataset", choices=["mock", "sparkov"], default="sparkov")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-id", choices=["lr", "rf", "lgbm"], default="lgbm")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["undersampling", "oversampling", "class_weight"],
    )
    parser.add_argument("--feature-set", default="baseline_v1")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    data_dir = args.data_dir or (
        ROOT / "data" / ("samples" if args.dataset == "mock" else "splits")
    )
    output_dir = args.output_dir or (ROOT / "results" / "imbalance" / args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)

    imb_cfg = load_imbalance_config(DEFAULT_IMBALANCE_CONFIG)
    seed = args.seed if args.seed is not None else imb_cfg.get("seed", 42)
    commit_hash = get_commit_hash()

    numeric, categorical = load_feature_columns()
    features = numeric + categorical

    train_df, val_df, manifest, split_hash = _load_dataset(args.dataset, data_dir)
    _validate_splits(
        train_df,
        val_df,
        features,
        manifest=manifest,
        expected_hash=split_hash,
    )

    X_train = train_df[features].copy()
    y_train = train_df["is_fraud"].astype(int)
    X_val = val_df[features].copy()
    y_val = val_df["is_fraud"].astype(int)

    for col in categorical:
        X_train[col] = X_train[col].astype(object).fillna("__MISSING__")
        X_val[col] = X_val[col].astype(object).fillna("__MISSING__")

    metrics_rows = []
    sample_rows = []

    for strategy in args.strategies:
        print(f"Running {args.model_id} with strategy={strategy} ...", flush=True)
        pipeline, elapsed, stats = train_with_imbalance(
            {"model_id": args.model_id, "strategy": strategy, "seed": seed},
            X_train,
            y_train,
        )

        # Evaluate on untouched natural validation split.
        predictions = prediction_frame(
            pipeline,
            X_val,
            val_df["trans_num"].to_numpy(),
            args.model_id,
            "validation",
        )
        ap = average_precision_score(y_val, predictions["score"])

        predictions.to_csv(
            output_dir / f"{args.model_id}_{strategy}_predictions.csv",
            index=False,
        )

        sample_rows.append({
            "model_id": args.model_id,
            "strategy": strategy,
            **stats,
        })

        metrics_rows.append({
            "model_id": args.model_id,
            "average_precision": float(ap),
            "train_seconds": float(elapsed),
            "seed": seed,
            "feature_set": args.feature_set,
            "strategy": strategy,
            "split_hash": split_hash,
            "commit_hash": commit_hash,
            "train_rows": len(train_df),
            "validation_rows": len(val_df),
            "resampled_train_rows": stats["after_total"],
        })
        print(
            f"{args.model_id}/{strategy}: AP={ap:.5f}, "
            f"train={stats['after_total']} rows, time={elapsed:.2f}s",
            flush=True,
        )

    pd.DataFrame(sample_rows).to_csv(output_dir / "sample_counts.csv", index=False)
    pd.DataFrame(metrics_rows).to_csv(output_dir / "metrics.csv", index=False)
    print(f"IMBALANCE RUN COMPLETED -> {output_dir}")


if __name__ == "__main__":
    run()
