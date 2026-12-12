
"""Run Sprint 2 behavioral feature experiments E4-E6."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from importlib.metadata import version

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data.split import stable_split_hash
from src.features.behavioral import FEATURES
from src.features.sprint2_integration import prepare_split
from src.models.preprocessing import load_feature_columns
from src.models.train import load_model_config, train
from src.models.predict import prediction_frame
from app.cli import validate_data_artifacts


ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT / "configs/models/behavioral.yaml"
BASELINE_CONFIG = ROOT / "configs/models/baseline.yaml"
FEATURE_CONFIG = ROOT / "configs/base_features.yaml"

EXPECTED_SPLIT_HASH = (
    "aabb7d14153b48bc353dc84d25b624cce"
    "1b74f321edb74edfc6138ba08faf5b8"
)

EXPECTED_ROWS = {
    "train": 1037340,
    "validation": 259335,
}

EXPERIMENT_IDS = {
    "lr": "E4",
    "rf": "E5",
    "lgbm": "E6",
}


def sha256_file(path):
    """Calculate SHA-256 without loading the whole file into memory."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def git_info():
    """Record source commit and working-tree status."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()

    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        text=True,
    ).strip()

    return commit, status


def validate_config(config):
    """Preserve the controlled comparison with Sprint 1."""
    baseline = load_model_config(BASELINE_CONFIG)
    experiment = config["experiment"]

    if config["models"] != baseline["models"]:
        raise ValueError("Hyperparameters differ from Sprint 1.")

    expected = {
        "feature_set": "behavioral_v1",
        "seed": 42,
        "dataset": "sparkov",
        "evaluation_split": "validation",
        "sampling_strategy": "none",
    }

    for key, value in expected.items():
        if experiment.get(key) != value:
            raise ValueError(f"Invalid experiment setting: {key}")

    if config["experiment_ids"] != EXPERIMENT_IDS:
        raise ValueError("Incorrect experiment IDs.")


def load_data():
    """Validate artifacts and prepare train/validation inputs."""
    print("Validating data artifacts ...", flush=True)

    contract = validate_data_artifacts()

    if contract["data_contract"] != "PASS":
        raise ValueError("Data contract validation failed.")

    if contract["behavioral_checksums"] != "PASS":
        raise ValueError("Behavioral checksum validation failed.")

    split_dir = ROOT / "data/splits"
    feature_dir = ROOT / "data/features/behavioral_v1"

    transactions = pd.read_parquet(
        ROOT / "data/processed/transactions.parquet"
    )

    manifest = pd.read_parquet(
        split_dir / "split_manifest.parquet"
    )

    split_metadata = json.loads(
        (split_dir / "split_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    feature_metadata = json.loads(
        (feature_dir / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    split_hash = stable_split_hash(manifest)

    if not (
        split_hash
        == split_metadata["split_hash"]
        == feature_metadata["split_hash"]
        == EXPECTED_SPLIT_HASH
    ):
        raise ValueError("Approved split hash mismatch.")

    if feature_metadata["feature_order"] != FEATURES:
        raise ValueError("Behavioral feature order mismatch.")

    numeric, categorical = load_feature_columns()
    numeric = numeric + FEATURES
    feature_order = numeric + categorical

    if len(feature_order) != 19:
        raise ValueError("Expected exactly 19 model features.")

    prepared = {}

    for split in ("train", "validation"):
        print(f"Preparing {split} ...", flush=True)

        features = pd.read_parquet(
            feature_dir / f"{split}.parquet"
        )

        X, y, ids = prepare_split(
            transactions,
            manifest,
            features,
            split,
        )

        if len(X) != EXPECTED_ROWS[split]:
            raise ValueError(f"Unexpected row count: {split}")

        if list(X.columns) != feature_order:
            raise ValueError(f"Feature order mismatch: {split}")

        if len(X) != len(y) or len(X) != len(ids):
            raise ValueError(f"Row alignment mismatch: {split}")

        if ids.isna().any() or ids.duplicated().any():
            raise ValueError(f"Invalid transaction IDs: {split}")

        if set(y.unique()) != {0, 1}:
            raise ValueError(f"Invalid labels: {split}")

        # Match categorical handling in Sprint 1.
        for column in categorical:
            X[column] = (
                X[column]
                .astype(object)
                .fillna("__MISSING__")
            )

        prepared[split] = (X, y.astype(int), ids)

        print(
            f"{split}: {len(X):,} rows, "
            f"{X.shape[1]} features, "
            f"{int(y.sum()):,} fraud cases",
            flush=True,
        )

    train_ids = prepared["train"][2]
    val_ids = prepared["validation"][2]

    if train_ids.isin(val_ids).any():
        raise ValueError("Train/validation ID overlap.")

    return (
        prepared,
        numeric,
        categorical,
        split_hash,
        feature_metadata,
    )


def run():
    parser = argparse.ArgumentParser(
        description="Run Sprint 2 experiments E4-E6."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/behavioral/sparkov",
    )

    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=ROOT / "artifacts/models/behavioral",
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate config and data without fitting models.",
    )

    args = parser.parse_args()

    config = load_model_config(CONFIG_PATH)
    validate_config(config)

    print("Experiment configuration: PASS", flush=True)

    (
        prepared,
        numeric,
        categorical,
        split_hash,
        feature_metadata,
    ) = load_data()

    X_train, y_train, train_ids = prepared["train"]
    X_val, y_val, val_ids = prepared["validation"]

    if args.check_only:
        print("SPRINT 2 DATA CHECK: PASS", flush=True)
        return

    output_dir = args.output_dir.resolve()
    artifact_dir = args.artifact_dir.resolve()

    if output_dir == artifact_dir:
        raise ValueError("Output and artifact directories must differ.")

    # Prevent accidental overwrite of existing experiment results.
    for directory in (output_dir, artifact_dir):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(
                f"Destination is not empty: {directory}"
            )

    commit_hash, git_status = git_info()

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    seed = config["experiment"]["seed"]
    config_sha256 = sha256_file(CONFIG_PATH)
    feature_order = numeric + categorical

    summary = []
    model_records = {}

    for model_id, experiment_id in EXPERIMENT_IDS.items():
        print(
            f"Training {experiment_id} ({model_id}) ...",
            flush=True,
        )

        fitted_model, elapsed = train(
            {
                "model_id": model_id,
                "seed": seed,
                "config_path": CONFIG_PATH,
                "numeric_features": numeric,
                "categorical_features": categorical,
            },
            X_train,
            y_train,
        )

        predictions = prediction_frame(
            fitted_model,
            X_val,
            val_ids,
            model_id,
            "validation",
        )

        if not predictions["trans_num"].astype("string").equals(
            val_ids.reset_index(drop=True).astype("string")
        ):
            raise ValueError("Prediction ID alignment mismatch.")

        ap = float(
            average_precision_score(
                y_val,
                predictions["score"],
            )
        )

        prediction_path = (
            output_dir / f"{model_id}_predictions.csv"
        )

        model_path = artifact_dir / f"{model_id}.joblib"

        predictions.to_csv(
            prediction_path,
            index=False,
        )

        # Save the complete fitted preprocessing + classifier pipeline.
        joblib.dump(fitted_model, model_path)

        transformed_features = (
            fitted_model.named_steps["preprocessor"]
            .get_feature_names_out()
            .tolist()
        )

        record = {
            "experiment_id": experiment_id,
            "model_id": model_id,
            "average_precision": ap,
            "train_seconds": float(elapsed),
            "seed": seed,
            "feature_set": "behavioral_v1",
            "strategy": "none",
            "split_hash": split_hash,
            "commit_hash": commit_hash,
            "train_rows": len(X_train),
            "validation_rows": len(X_val),
        }

        summary.append(record)

        model_records[model_id] = {
            **record,
            "model_path": str(model_path.relative_to(ROOT))
            if model_path.is_relative_to(ROOT)
            else str(model_path),
            "model_sha256": sha256_file(model_path),
            "prediction_file": prediction_path.name,
            "prediction_sha256": sha256_file(prediction_path),
            "config_sha256": config_sha256,
            "transformed_feature_names": transformed_features,
            "transformed_feature_count": len(transformed_features),
        }

        print(
            f"{experiment_id} ({model_id}): "
            f"AP={ap:.6f}, time={elapsed:.2f}s",
            flush=True,
        )

        del fitted_model

    metrics_path = output_dir / "metrics.csv"

    pd.DataFrame(summary).to_csv(
        metrics_path,
        index=False,
    )

    metadata = {
        "status": "completed",
        "dataset": "sparkov",
        "feature_set": "behavioral_v1",
        "strategy": "none",
        "seed": seed,
        "evaluation_split": "validation",
        "primary_metric": "average_precision",
        "split_hash": split_hash,
        "commit_hash": commit_hash,
        "git_status": git_status,
        "config_path": "configs/models/behavioral.yaml",
        "config_sha256": config_sha256,
        "base_feature_config_sha256": sha256_file(
            FEATURE_CONFIG
        ),
        "feature_metadata_sha256": sha256_file(
            ROOT / "data/features/behavioral_v1/metadata.json"
        ),
        "numeric_features": numeric,
        "categorical_features": categorical,
        "feature_order": feature_order,
        "feature_count": len(feature_order),
        "behavioral_inputs": feature_metadata["inputs"],
        "behavioral_outputs": {
            split: feature_metadata["outputs"][split]
            for split in ("train", "validation")
        },
        "train_rows": len(X_train),
        "validation_rows": len(X_val),
        "train_fraud": int(y_train.sum()),
        "validation_fraud": int(y_val.sum()),
        "test_used_for_model_selection": False,
        "metrics_sha256": sha256_file(metrics_path),
        "versions": {
            "python": sys.version.split()[0],
            "pandas": version("pandas"),
            "numpy": version("numpy"),
            "pyarrow": version("pyarrow"),
            "scikit-learn": version("scikit-learn"),
            "lightgbm": version("lightgbm"),
            "joblib": version("joblib"),
        },
        "models": model_records,
    }

    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("SPRINT 2 BEHAVIORAL RUN COMPLETED", flush=True)


if __name__ == "__main__":
    run()
