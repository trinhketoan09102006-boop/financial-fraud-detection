
"""Shared data preparation for the extended LightGBM study."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

from src.data.split import (
    choose_timestamp_cutoff,
    stable_split_hash,
)
from src.features.behavioral import FEATURES
from src.features.sprint2_integration import prepare_split
from src.models.preprocessing import load_feature_columns
from src.models.run_behavioral import (
    EXPECTED_SPLIT_HASH,
    EXPECTED_ROWS,
    EXPECTED_FRAUD,
    sha256_file,
    verify_source_checksums,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/models/lightgbm_optimization.yaml"
SPLIT_DIR = ROOT / "data/splits"
FEATURE_DIR = ROOT / "data/features/behavioral_v1"


@dataclass
class SplitData:
    X: pd.DataFrame
    y: pd.Series
    ids: pd.Series
    timestamps: pd.Series

    def subset(self, mask):
        return SplitData(
            X=self.X.loc[mask].reset_index(drop=True),
            y=self.y.loc[mask].reset_index(drop=True),
            ids=self.ids.loc[mask].reset_index(drop=True),
            timestamps=self.timestamps.loc[mask].reset_index(drop=True),
        )


def load_study_config(path=CONFIG_PATH):
    """Load the approved experimental protocol."""
    with Path(path).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    experiment = config["experiment"]
    protocol = config["protocol"]

    if (
        experiment["model_id"] != "lgbm"
        or experiment["seed"] != 42
        or experiment["sampling_strategy"] != "none"
    ):
        raise ValueError("Unexpected experiment configuration.")

    expected_protocol = {
        "split_method": "temporal",
        "cutoff_policy": "nearest_row_count",
        "fit_fraction": 0.8,
        "tuning_fraction": 0.2,
        "development_holdout": "validation",
        "test_allowed": False,
        "threshold_source": "tuning",
        "threshold_method": "target_fpr",
        "target_fpr": 0.01,
        "primary_metric": "average_precision",
    }

    for key, value in expected_protocol.items():
        if protocol.get(key) != value:
            raise ValueError(f"Protocol mismatch: {key}")

    if config["output"]["overwrite"] is not False:
        raise ValueError("Overwriting historical results is forbidden.")

    if experiment["reference_config"] != (
        "configs/models/behavioral.yaml"
    ):
        raise ValueError("Unexpected reference configuration.")

    groups = config["feature_groups"]
    grouped_features = [
        feature
        for group in groups.values()
        for feature in group
    ]

    if (
        len(grouped_features) != len(FEATURES)
        or set(grouped_features) != set(FEATURES)
    ):
        raise ValueError("Invalid behavioral feature groups.")

    return config


def feature_columns(config, experiment_id):
    """Return selected features in canonical model order."""
    numeric, categorical = load_feature_columns()

    group_names = config["feature_ablation"][experiment_id]

    selected = {
        feature
        for name in group_names
        for feature in config["feature_groups"][name]
    }

    behavioral = [
        feature for feature in FEATURES
        if feature in selected
    ]

    return list(numeric) + behavioral, list(categorical)


def _load_original_split(split, manifest, metadata):
    """Read only an approved development split."""
    if split not in {"train", "validation"}:
        raise ValueError("Locked test split is forbidden.")

    numeric, categorical = load_feature_columns()

    required = list(numeric) + list(categorical) + [
        "trans_num",
        "is_fraud",
        "timestamp",
    ]

    transaction_path = SPLIT_DIR / f"{split}.parquet"
    feature_path = FEATURE_DIR / f"{split}.parquet"

    actual_feature_hash = sha256_file(feature_path)
    expected_feature_hash = metadata["outputs"][split]["sha256"]

    if actual_feature_hash != expected_feature_hash:
        raise ValueError(f"Behavioral checksum mismatch: {split}")

    transactions = pd.read_parquet(
        transaction_path,
        columns=required,
    )

    transactions = transactions.sort_values(
        ["timestamp", "trans_num"],
        kind="mergesort",
    ).reset_index(drop=True)

    if transactions["timestamp"].isna().any():
        raise ValueError(f"Missing timestamp: {split}")

    features = pd.read_parquet(feature_path)

    selected_manifest = manifest.loc[
        manifest["split"] == split
    ].copy()

    X, y, ids = prepare_split(
        transactions,
        selected_manifest,
        features,
        split,
    )

    if len(X) != EXPECTED_ROWS[split]:
        raise ValueError(f"Unexpected row count: {split}")

    if int(y.sum()) != EXPECTED_FRAUD[split]:
        raise ValueError(f"Unexpected fraud count: {split}")

    if list(X.columns) != list(numeric) + FEATURES + list(categorical):
        raise ValueError("Invalid feature order.")

    if not ids.astype("string").equals(
        transactions["trans_num"].astype("string")
    ):
        raise ValueError("Transaction alignment mismatch.")

    for column in categorical:
        X[column] = X[column].astype(object).fillna("__MISSING__")

    return SplitData(
        X=X,
        y=y.astype(int),
        ids=ids,
        timestamps=transactions["timestamp"],
    )


def load_study_data(config, include_holdout=False):
    """Create fit/tuning splits without reading locked test data."""
    manifest_path = SPLIT_DIR / "split_manifest.parquet"

    manifest = pd.read_parquet(
        manifest_path,
        columns=["trans_num", "split"],
    )

    split_metadata = json.loads(
        (SPLIT_DIR / "split_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    metadata_path = FEATURE_DIR / "metadata.json"
    metadata_bytes = metadata_path.read_bytes()
    feature_metadata = json.loads(metadata_bytes)

    source_hashes = verify_source_checksums(feature_metadata)

    split_hash = stable_split_hash(manifest)

    if not (
        split_hash
        == split_metadata["split_hash"]
        == feature_metadata["split_hash"]
        == EXPECTED_SPLIT_HASH
    ):
        raise ValueError("Original split hash mismatch.")

    if feature_metadata["feature_order"] != FEATURES:
        raise ValueError("Invalid behavioral feature order.")

    original_train = _load_original_split(
        "train",
        manifest,
        feature_metadata,
    )

    group_sizes = original_train.timestamps.groupby(
        original_train.timestamps,
        sort=True,
    ).size()

    target_rows = int(
        len(original_train.X)
        * config["protocol"]["fit_fraction"]
    )

    cutoff = choose_timestamp_cutoff(
        group_sizes,
        target_rows,
        policy=config["protocol"]["cutoff_policy"],
    )

    fit = original_train.subset(
        original_train.timestamps < cutoff
    )

    tuning = original_train.subset(
        original_train.timestamps >= cutoff
    )

    if fit.X.empty or tuning.X.empty:
        raise ValueError("Empty development split.")

    if fit.timestamps.max() >= tuning.timestamps.min():
        raise ValueError("Temporal overlap detected.")

    if fit.ids.isin(tuning.ids).any():
        raise ValueError("Transaction ID overlap detected.")

    for name, data in {"fit": fit, "tuning": tuning}.items():
        if set(data.y.unique()) != {0, 1}:
            raise ValueError(f"Both classes required: {name}")

    dev_manifest = pd.concat(
        [
            pd.DataFrame({
                "trans_num": fit.ids,
                "split": "fit",
            }),
            pd.DataFrame({
                "trans_num": tuning.ids,
                "split": "tuning",
            }),
            manifest.loc[
                manifest["split"] == "validation",
                ["trans_num"],
            ].assign(split="development_holdout"),
        ],
        ignore_index=True,
    )

    if dev_manifest["trans_num"].duplicated().any():
        raise ValueError("Development manifest overlap.")

    result = {
        "fit": fit,
        "tuning": tuning,
        "split_hash": split_hash,
        "development_split_hash": stable_split_hash(dev_manifest),
        "development_manifest": dev_manifest,
        "cutoff": cutoff.isoformat(),
        "source_hashes": source_hashes,
        "feature_metadata_sha256": hashlib.sha256(
            metadata_bytes
        ).hexdigest(),
    }

    if include_holdout:
        holdout = _load_original_split(
            "validation",
            manifest,
            feature_metadata,
        )

        if tuning.timestamps.max() >= holdout.timestamps.min():
            raise ValueError("Development holdout overlap.")

        result["development_holdout"] = holdout

    if metadata_path.read_bytes() != metadata_bytes:
        raise ValueError("Feature metadata changed during loading.")

    return result

def fit_lgbm_on_tuning(
    config,
    data,
    numeric,
    categorical,
    model_config_path=None,
):
    """Fit on fit data and evaluate on tuning only."""
    from sklearn.metrics import average_precision_score

    from src.models.train import train
    from src.models.predict import predict_score, prediction_frame
    from src.evaluation.metrics import evaluate
    from src.evaluation.threshold import threshold_for_fpr

    if "development_holdout" in data:
        raise ValueError("Holdout must remain closed during tuning.")

    columns = list(numeric) + list(categorical)

    fit = data["fit"]
    tuning = data["tuning"]

    X_fit = fit.X[columns]
    X_tuning = tuning.X[columns]

    reference_path = (
        model_config_path
        or ROOT / config["experiment"]["reference_config"]
    )

    model, elapsed = train(
        {
            "model_id": "lgbm",
            "seed": config["experiment"]["seed"],
            "config_path": reference_path,
            "numeric_features": numeric,
            "categorical_features": categorical,
        },
        X_fit,
        fit.y,
    )

    predictions = prediction_frame(
        model,
        X_tuning,
        tuning.ids,
        "lgbm",
        "tuning",
    )

    if not predictions["trans_num"].astype("string").equals(
        tuning.ids.astype("string")
    ):
        raise ValueError("Prediction ID alignment mismatch.")

    scores = predictions["score"].to_numpy()

    target_fpr = config["protocol"]["target_fpr"]

    threshold = threshold_for_fpr(
        tuning.y,
        scores,
        target_fpr,
    )

    metrics = evaluate(
        tuning.y,
        scores,
        threshold,
    )

    metrics["average_precision"] = metrics.pop("pr_auc")

    fit_scores = predict_score(model, X_fit)

    metrics["fit_ap"] = float(
        average_precision_score(fit.y, fit_scores)
    )

    metrics["ap_gap"] = (
        metrics["fit_ap"] - metrics["average_precision"]
    )

    metrics["train_seconds"] = float(elapsed)
    metrics["target_fpr"] = target_fpr
    metrics["threshold_source"] = "tuning"

    return model, predictions, metrics
