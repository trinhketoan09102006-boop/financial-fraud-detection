
"""Run Sprint 2 behavioral feature experiments E4-E6."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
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

EXPECTED_FRAUD = {"train": 5968, "validation": 1538}
SOURCE_PATHS = {
    "processed_sha256": "data/processed/transactions.parquet",
    "manifest_sha256": "data/splits/split_manifest.parquet",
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


def verify_source_checksums(feature_metadata):
    """Bind the feature inputs to the actual files at the approved paths."""
    if not isinstance(feature_metadata, dict):
        raise ValueError("Invalid behavioral feature metadata.")
    inputs = feature_metadata.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Missing behavioral input provenance.")

    verified = {}
    for key, relative_path in SOURCE_PATHS.items():
        expected = inputs.get(key)
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"Invalid behavioral input SHA-256: {key}")
        actual = sha256_file(ROOT / relative_path)
        if actual != expected:
            raise ValueError(f"Source SHA-256 mismatch: {relative_path}")
        verified[key] = actual
    return verified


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

    feature_dir = ROOT / "data/features/behavioral_v1"
    metadata_path = feature_dir / "metadata.json"
    metadata_bytes = metadata_path.read_bytes()
    feature_metadata = json.loads(metadata_bytes)
    verified_inputs = verify_source_checksums(feature_metadata)

    contract = validate_data_artifacts(ROOT)

    if contract["data_contract"] != "PASS":
        raise ValueError("Data contract validation failed.")

    if contract["behavioral_checksums"] != "PASS":
        raise ValueError("Behavioral checksum validation failed.")

    split_dir = ROOT / "data/splits"
    transactions = pd.read_parquet(ROOT / SOURCE_PATHS["processed_sha256"])
    manifest = pd.read_parquet(ROOT / SOURCE_PATHS["manifest_sha256"])

    split_metadata = json.loads(
        (split_dir / "split_metadata.json").read_text(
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

        if int(y.sum()) != EXPECTED_FRAUD[split]:
            raise ValueError(f"Unexpected fraud count: {split}")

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

    if metadata_path.read_bytes() != metadata_bytes:
        raise ValueError("Behavioral metadata changed during data preparation.")
    verify_source_checksums(feature_metadata)

    return (
        prepared,
        numeric,
        categorical,
        split_hash,
        feature_metadata,
        verified_inputs,
        hashlib.sha256(metadata_bytes).hexdigest(),
    )


@contextmanager
def stage_publication(output_dir, artifact_dir):
    """Own both destinations and publish results last as the commit point."""
    destinations = (output_dir.resolve(), artifact_dir.resolve())
    output_dir, artifact_dir = destinations
    if output_dir.is_relative_to(artifact_dir) or artifact_dir.is_relative_to(output_dir):
        raise ValueError("Output and artifact directories must be disjoint.")

    with ExitStack() as cleanup:
        stages = {}
        for destination in sorted(destinations):
            destination.parent.mkdir(parents=True, exist_ok=True)
            lock = destination.with_name(f".{destination.name}.sprint2.lock")
            try:
                lock.mkdir()
            except FileExistsError as error:
                raise FileExistsError(f"Destination is owned by another run: {destination}") from error
            cleanup.callback(lock.rmdir)
            if destination.exists() and (
                not destination.is_dir() or any(destination.iterdir())
            ):
                raise FileExistsError(f"Destination is not empty: {destination}")
            stages[destination] = Path(cleanup.enter_context(TemporaryDirectory(
                prefix=f".{destination.name}.sprint2-", dir=destination.parent,
            )))

        yield stages[output_dir], stages[artifact_dir]

        published = []
        removed_empty = []
        try:
            for destination in (artifact_dir, output_dir):
                if destination.exists():
                    destination.rmdir()  # Fails if another writer populated it.
                    removed_empty.append(destination)
                stages[destination].rename(destination)
                published.append(destination)
        except BaseException:
            for destination in reversed(published):
                destination.rename(stages[destination])
            for destination in removed_empty:
                destination.mkdir(exist_ok=True)
            raise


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

    if args.check_only:
        load_data()
        print("SPRINT 2 DATA CHECK: PASS", flush=True)
        return

    output_dir = args.output_dir.resolve()
    artifact_dir = args.artifact_dir.resolve()
    with stage_publication(output_dir, artifact_dir) as (staged_output, staged_artifacts):
        write_run(config, load_data(), staged_output, staged_artifacts, artifact_dir)

    print("SPRINT 2 BEHAVIORAL RUN COMPLETED", flush=True)


def write_run(config, data, output_dir, artifact_dir, final_artifact_dir):
    (
        prepared, numeric, categorical, split_hash, feature_metadata,
        verified_inputs, metadata_sha,
    ) = data
    X_train, y_train, _ = prepared["train"]
    X_val, y_val, val_ids = prepared["validation"]

    commit_hash, git_status = git_info()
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
        published_path = final_artifact_dir / model_path.name
        if published_path.is_relative_to(ROOT):
            published_path = published_path.relative_to(ROOT)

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
            "model_path": published_path.as_posix(),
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
        "feature_metadata_sha256": metadata_sha,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "feature_order": feature_order,
        "feature_count": len(feature_order),
        "behavioral_inputs": verified_inputs,
        "source_checksum_verification": "verified",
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

if __name__ == "__main__":
    run()
