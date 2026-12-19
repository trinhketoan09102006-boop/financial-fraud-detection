
"""Freeze extended LightGBM experiments before holdout evaluation."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import re

import pandas as pd

from src.features.behavioral import FEATURES
from src.models.preprocessing import load_feature_columns

from src.models.lightgbm_study import (
    ROOT,
    CONFIG_PATH,
    EXPECTED_SPLIT_HASH,
    EXPECTED_ROWS,
    EXPECTED_FRAUD,
    load_study_config,
)

from src.models.run_sensitivity import get_versions
from src.models.run_behavioral import sha256_file


BASE = ROOT / "results/lightgbm/sparkov"

RUNS = [
    (
        "feature_ablation",
        "fa_tuning_v1",
        "feature_ablation.csv",
        "metrics_sha256",
        {f"FA{i}": f"FA{i}" for i in range(6)},
    ),
    (
        "sensitivity",
        "sensitivity_tuning_v1",
        "sensitivity.csv",
        "metrics_sha256",
        {f"S{i:02d}": f"S{i:02d}" for i in range(21)},
    ),
    (
        "optimization",
        "optuna_tuning_v1",
        "comparison.csv",
        "comparison_sha256",
        {
            "reference": "FA5",
            "optuna_best": "OPTUNA_BEST",
        },
    ),
    (
        "temporal_window",
        "tw_tuning_v1",
        "temporal_window.csv",
        "metrics_sha256",
        {f"TW{i}": f"TW{i}" for i in range(5)},
    ),
]

STUDY_REFERENCES = {
    "feature_ablation": "FA0",
    "sensitivity": "S00",
    "optimization": "FA5",
    "temporal_window": "TW0",
}


def freeze(study_id):
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",
        study_id,
    ):
        raise ValueError("Invalid study ID.")

    lock_path = (
        BASE / "study_locks" / f"{study_id}.json"
    )

    if lock_path.exists():
        raise FileExistsError("Study lock already exists.")

    config = load_study_config()

    locked_files = {}
    locked_models = []
    shared = None
    selected_candidates = {}

    reference_config_path = (
        ROOT / config["experiment"]["reference_config"]
    )

    baseline_numeric, categorical = load_feature_columns()

    def bind_file(path, expected=None):
        path = Path(path)

        if not path.is_absolute():
            path = ROOT / path

        path = path.resolve()

        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError("Path escapes repository.")

        key = path.relative_to(ROOT).as_posix()

        if key in locked_files:
            actual = locked_files[key]
        else:
            actual = sha256_file(path)
            locked_files[key] = actual

        if expected is not None and actual != expected:
            raise ValueError(f"Checksum mismatch: {key}")

        return actual

    original_test_lock = (
        ROOT
        / "results/evaluation/sparkov/ablation/lock.json"
    )

    original_lock_hash = bind_file(original_test_lock)

    old_lock = json.loads(
        original_test_lock.read_text(encoding="utf-8")
    )

    if (
        old_lock["test_evaluated"] is not True
        or old_lock["split_hash"] != EXPECTED_SPLIT_HASH
    ):
        raise ValueError("Official test lock is invalid.")

    bind_file(CONFIG_PATH)
    bind_file(Path(__file__))

    reference_config_hash = bind_file(reference_config_path)

    for group, run_id, csv_name, hash_key, mapping in RUNS:
        run_dir = BASE / group / run_id

        metadata_path = run_dir / "run_metadata.json"
        csv_path = run_dir / csv_name

        bind_file(metadata_path)

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        if (
            metadata["status"] != "completed"
            or metadata["test_used"] is not False
            or metadata["development_holdout_evaluated"] is not False
        ):
            raise ValueError(f"Invalid source run: {group}")

        if metadata["protocol"] != config["protocol"]:
            raise ValueError(f"Protocol mismatch: {group}")

        if metadata["split_hash"] != EXPECTED_SPLIT_HASH:
            raise ValueError("Original split hash mismatch.")

        for key, value in get_versions().items():
            if metadata["versions"].get(key) != value:
                raise ValueError(
                    f"Environment mismatch: {group}/{key}"
                )

        if "optuna" in metadata["versions"]:
            if metadata["versions"]["optuna"] != version("optuna"):
                raise ValueError("Optuna version mismatch.")

        current = {
            key: metadata[key]
            for key in [
                "split_hash",
                "development_split_hash",
                "cutoff",
                "fit_rows",
                "tuning_rows",
                "source_hashes",
            ]
        }

        if shared is None:
            shared = current
        elif current != shared:
            raise ValueError(
                f"Development split mismatch: {group}"
            )

        for path, expected_hash in metadata["input_hashes"].items():
            bind_file(path, expected_hash)

        if "feature_metadata_sha256" in metadata:
            bind_file(
                ROOT / "data/features/behavioral_v1/metadata.json",
                metadata["feature_metadata_sha256"],
            )

        bind_file(csv_path, metadata[hash_key])

        table = pd.read_csv(csv_path)

        if (
            len(table) != len(mapping)
            or set(table["experiment_id"]) != set(mapping.values())
            or set(metadata["models"]) != set(mapping)
        ):
            raise ValueError(
                f"Unexpected experiment list: {group}"
            )

        if group == "sensitivity":
            best_row = table.loc[
                table["average_precision"].idxmax()
            ]

            selected_candidates["best_ofat"] = str(
                best_row["experiment_id"]
            )

        if group == "optimization":
            trials_path = run_dir / "trials.csv"

            bind_file(
                trials_path,
                metadata["trials_sha256"],
            )

            bind_file(
                run_dir / "best_params.json",
                metadata["best_params_sha256"],
            )

            trials = pd.read_csv(trials_path)

            completed = trials.loc[
                trials["state"] == "COMPLETE"
            ]

            if (
                len(completed) != 20
                or metadata["failed_trials"] != 0
            ):
                raise ValueError(
                    "Unexpected Optuna trial status."
                )

            best_trial = completed.loc[
                completed["objective_ap"].idxmax()
            ]

            if int(best_trial["trial_number"]) != metadata["best_trial"]:
                raise ValueError("Optuna best trial mismatch.")

            selected_candidates["best_optuna_trial"] = int(
                best_trial["trial_number"]
            )

        for model_key, experiment_id in mapping.items():
            record = dict(
                metadata["models"][model_key]
            )

            row = table.loc[
                table["experiment_id"] == experiment_id
            ].iloc[0]

            if (
                row["eval_split"] != "tuning"
                or row["sampling_strategy"] != "none"
                or record["threshold_source"] != "tuning"
            ):
                raise ValueError(
                    f"Invalid threshold provenance: {experiment_id}"
                )

            threshold = float(record["threshold"])

            if (
                not math.isfinite(threshold)
                or threshold < 0
                or not math.isclose(
                    threshold,
                    float(row["threshold"]),
                    abs_tol=1e-12,
                )
            ):
                raise ValueError("Invalid locked threshold.")

            features = record["features"]

            expected_features = (
                list(baseline_numeric)
                + [
                    feature
                    for feature in FEATURES
                    if feature in features
                ]
                + list(categorical)
            )

            if features != expected_features:
                raise ValueError(
                    f"Invalid feature order: {experiment_id}"
                )

            bind_file(
                record["model_path"],
                record["model_sha256"],
            )

            bind_file(
                record["prediction_path"],
                record["prediction_sha256"],
            )

            if "config_path" not in record:
                record["config_path"] = (
                    reference_config_path.relative_to(ROOT).as_posix()
                )

                record["config_sha256"] = reference_config_hash

            bind_file(
                record["config_path"],
                record["config_sha256"],
            )

            locked_models.append({
                "study": group,
                "experiment_id": experiment_id,
                "tuning_ap": float(row["average_precision"]),
                **record,
            })

        print(
            f"{group}: {len(mapping)} configurations verified.",
            flush=True,
        )

    unique_models = {}

    for item in locked_models:
        key = item["model_path"]

        signature = (
            item["model_sha256"],
            item["threshold"],
            tuple(item["features"]),
        )

        if (
            key in unique_models
            and unique_models[key] != signature
        ):
            raise ValueError("Inconsistent reused model.")

        unique_models[key] = signature

    if len(locked_models) != 34 or len(unique_models) != 30:
        raise ValueError("Unexpected locked model count.")

    lock = {
        "study_id": study_id,
        "status": "locked_before_holdout",
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": config["protocol"],
        **shared,
        "study_references": STUDY_REFERENCES,
        "selected_candidates": selected_candidates,
        "holdout_rows": EXPECTED_ROWS["validation"],
        "holdout_fraud": EXPECTED_FRAUD["validation"],
        "evaluation_rows": len(locked_models),
        "unique_models": len(unique_models),
        "original_test_lock_path": (
            original_test_lock.relative_to(ROOT).as_posix()
        ),
        "original_test_lock_sha256": original_lock_hash,
        "development_holdout_evaluated": False,
        "test_used": False,
        "locked_files": locked_files,
        "models": locked_models,
    }

    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("x", encoding="utf-8") as f:
        json.dump(
            lock,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\nDEVELOPMENT STUDY LOCKED")
    print(f"Evaluation rows: {len(locked_models)}")
    print(f"Unique models: {len(unique_models)}")
    print(f"Selected candidates: {selected_candidates}")
    print(f"Lock: {lock_path}")
    print(f"Lock SHA-256: {sha256_file(lock_path)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-id", required=True)
    args = parser.parse_args()

    freeze(args.study_id)


if __name__ == "__main__":
    main()
