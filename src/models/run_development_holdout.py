
"""Evaluate frozen LightGBM models on the development holdout."""

import argparse
import json
import math
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

from src.evaluation.metrics import evaluate
from src.models.lightgbm_study import (
    load_study_config,
    load_study_data,
)
from src.models.predict import prediction_frame
from src.models.run_behavioral import (
    sha256_file,
    stage_publication,
)
from src.models.run_sensitivity import get_versions


ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "results/lightgbm/sparkov"
ARTIFACTS = ROOT / "artifacts/models/lightgbm/sparkov"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def repo_path(value):
    path = (ROOT / value).resolve()

    require(
        path.is_relative_to(ROOT),
        f"Path outside repository: {value}",
    )

    require(
        not (
            path.is_relative_to(ROOT / "data")
            and path.stem.lower() == "test"
        ),
        f"Locked test access forbidden: {value}",
    )

    return path


def relative_path(path):
    return path.relative_to(ROOT).as_posix()


def verify_lock(study_id, expected_sha256):
    require(
        re.fullmatch(r"[A-Za-z0-9_-]+", study_id),
        "Invalid study ID.",
    )

    lock_path = (
        RESULTS / "study_locks" / f"{study_id}.json"
    )

    require(
        sha256_file(lock_path) == expected_sha256,
        "Study lock SHA-256 mismatch.",
    )

    lock = json.loads(
        lock_path.read_text(encoding="utf-8")
    )

    require(lock["study_id"] == study_id, "Wrong study ID.")
    require(
        lock["status"] == "locked_before_holdout",
        "Unexpected lock status.",
    )
    require(lock["test_used"] is False, "Test use forbidden.")
    require(
        lock["development_holdout_evaluated"] is False,
        "Unexpected holdout status.",
    )

    protocol = lock["protocol"]

    require(
        protocol["test_allowed"] is False,
        "Test access forbidden.",
    )
    require(
        protocol["development_holdout"] == "validation",
        "Unexpected holdout split.",
    )
    require(
        protocol["threshold_source"] == "tuning",
        "Threshold must come from tuning.",
    )
    require(
        protocol["primary_metric"] == "average_precision",
        "Unexpected primary metric.",
    )

    verified = {}

    def verify_file(path_value, expected):
        path = repo_path(path_value)

        if path not in verified:
            verified[path] = sha256_file(path)

        require(
            verified[path] == expected,
            f"Checksum mismatch: {path_value}",
        )

    for path, checksum in lock["locked_files"].items():
        verify_file(path, checksum)

    verify_file(
        lock["original_test_lock_path"],
        lock["original_test_lock_sha256"],
    )

    models = lock["models"]

    require(
        len(models) == lock["evaluation_rows"],
        "Evaluation row count mismatch.",
    )

    unique_models = {}
    experiment_keys = set()

    for item in models:
        key = (item["study"], item["experiment_id"])

        require(
            key not in experiment_keys,
            f"Duplicate experiment: {key}",
        )
        experiment_keys.add(key)

        require(
            item["threshold_source"] == "tuning",
            f"Unexpected threshold source: {key}",
        )

        threshold = float(item["threshold"])

        require(
            math.isfinite(threshold),
            f"Non-finite threshold: {key}",
        )

        verify_file(item["model_path"], item["model_sha256"])
        verify_file(
            item["prediction_path"],
            item["prediction_sha256"],
        )
        verify_file(item["config_path"], item["config_sha256"])

        model_path = item["model_path"]

        if model_path in unique_models:
            previous = unique_models[model_path]

            for field in (
                "features",
                "params",
                "threshold",
                "model_sha256",
            ):
                require(
                    previous[field] == item[field],
                    f"Inconsistent reused model: {model_path}",
                )
        else:
            unique_models[model_path] = item

    require(
        len(unique_models) == lock["unique_models"],
        "Unique model count mismatch.",
    )

    for study, reference in lock["study_references"].items():
        require(
            (study, reference) in experiment_keys,
            f"Missing reference: {study}/{reference}",
        )

    print("STUDY LOCK AND ARTIFACTS: PASS")
    print(f"Verified files: {len(verified)}")
    print(f"Evaluation rows: {len(models)}")
    print(f"Unique models: {len(unique_models)}")

    return lock_path, lock


def holdout_hashes():
    paths = (
        "data/splits/validation.parquet",
        "data/features/behavioral_v1/validation.parquet",
    )

    return {
        path: sha256_file(ROOT / path)
        for path in paths
    }


def evaluate_model(item, holdout):
    model = joblib.load(repo_path(item["model_path"]))

    require(
        list(model.feature_names_in_) == item["features"],
        f"Feature order mismatch: {item['experiment_id']}",
    )

    classifier = model.steps[-1][1]

    require(
        classifier.get_params(deep=False) == item["params"],
        f"Parameter mismatch: {item['experiment_id']}",
    )

    prediction = prediction_frame(
        model,
        holdout.X[item["features"]],
        holdout.ids,
        "lgbm",
        "development_holdout",
    )

    require(
        prediction["trans_num"].astype(str).tolist()
        == [str(value) for value in holdout.ids],
        "Prediction ID mismatch.",
    )

    scores = prediction["score"].to_numpy(dtype=float)

    require(
        np.isfinite(scores).all(),
        "Non-finite prediction scores.",
    )

    metrics = evaluate(
        holdout.y,
        scores,
        threshold=float(item["threshold"]),
    )

    metrics["average_precision"] = float(
        average_precision_score(holdout.y, scores)
    )

    return metrics, prediction


def run(study_id, lock_sha256, check_only=False):
    lock_path, lock = verify_lock(study_id, lock_sha256)

    if check_only:
        print("CHECK ONLY: no holdout predictions performed.")
        return

    config = load_study_config()

    require(
        config["protocol"] == lock["protocol"],
        "Study protocol changed.",
    )

    output_dir = (
        RESULTS / "development_holdout" / study_id
    )

    artifact_dir = (
        ARTIFACTS / "development_holdout" / study_id
    )

    with stage_publication(output_dir, artifact_dir) as (
        output_stage,
        artifact_stage,
    ):
        print("Preparing locked development holdout ...")

        hashes_before = holdout_hashes()

        data = load_study_data(
            config,
            include_holdout=True,
        )

        for key in (
            "split_hash",
            "development_split_hash",
            "cutoff",
        ):
            require(
                data[key] == lock[key],
                f"Development data mismatch: {key}",
            )

        for key, value in lock["source_hashes"].items():
            require(
                data["source_hashes"].get(key) == value,
                f"Source hash mismatch: {key}",
            )

        require(
            len(data["fit"].X) == lock["fit_rows"],
            "Fit row count mismatch.",
        )
        require(
            len(data["tuning"].X) == lock["tuning_rows"],
            "Tuning row count mismatch.",
        )

        holdout = data["development_holdout"]

        require(
            len(holdout.X) == lock["holdout_rows"],
            "Holdout row count mismatch.",
        )
        require(
            int(holdout.y.sum()) == lock["holdout_fraud"],
            "Holdout fraud count mismatch.",
        )

        predictions_dir = artifact_stage / "predictions"
        predictions_dir.mkdir()

        cache = {}
        rows = []

        for item in lock["models"]:
            model_path = item["model_path"]
            study = item["study"]
            experiment_id = item["experiment_id"]

            if model_path not in cache:
                print(f"Evaluating {study}/{experiment_id}")

                metrics, prediction = evaluate_model(
                    item,
                    holdout,
                )

                filename = (
                    f"{study}_{experiment_id}_holdout.csv"
                )

                staged_prediction = (
                    predictions_dir / filename
                )

                prediction.to_csv(
                    staged_prediction,
                    index=False,
                )

                final_prediction = (
                    artifact_dir / "predictions" / filename
                )

                cache[model_path] = {
                    "metrics": metrics,
                    "prediction_path": relative_path(
                        final_prediction
                    ),
                    "prediction_sha256": sha256_file(
                        staged_prediction
                    ),
                }
            else:
                print(f"Reusing {study}/{experiment_id}")

            saved = cache[model_path]
            metrics = saved["metrics"]

            row = {
                "study": study,
                "experiment_id": experiment_id,
                "feature_count": len(item["features"]),
                "tuning_ap": float(item["tuning_ap"]),
                **metrics,
                "holdout_minus_tuning_ap": (
                    metrics["average_precision"]
                    - float(item["tuning_ap"])
                ),
                "threshold_source": "tuning",
                "model_path": model_path,
                "model_sha256": item["model_sha256"],
                "prediction_path": saved["prediction_path"],
                "prediction_sha256": saved["prediction_sha256"],
            }

            rows.append(row)

        require(
            len(rows) == lock["evaluation_rows"],
            "Incomplete evaluation.",
        )
        require(
            len(cache) == lock["unique_models"],
            "Incomplete unique model evaluation.",
        )

        table = pd.DataFrame(rows)

        reference_aps = {}

        for study, experiment_id in (
            lock["study_references"].items()
        ):
            reference = table[
                (table["study"] == study)
                & (table["experiment_id"] == experiment_id)
            ]

            require(
                len(reference) == 1,
                f"Invalid reference: {study}",
            )

            reference_aps[study] = float(
                reference.iloc[0]["average_precision"]
            )

        table["delta_ap_vs_study_reference"] = (
            table["average_precision"]
            - table["study"].map(reference_aps)
        )

        require(
            holdout_hashes() == hashes_before,
            "Holdout data changed during evaluation.",
        )

        require(
            sha256_file(lock_path) == lock_sha256,
            "Study lock changed during evaluation.",
        )

        require(
            sha256_file(
                repo_path(lock["original_test_lock_path"])
            ) == lock["original_test_lock_sha256"],
            "Original test lock changed.",
        )

        metrics_path = output_stage / "holdout_results.csv"

        table.to_csv(metrics_path, index=False)

        metadata = {
            "study_id": study_id,
            "status": "completed",
            "study_lock_path": relative_path(lock_path),
            "study_lock_sha256": lock_sha256,
            "original_test_lock_sha256": (
                lock["original_test_lock_sha256"]
            ),
            "protocol": lock["protocol"],
            "split_hash": lock["split_hash"],
            "development_split_hash": (
                lock["development_split_hash"]
            ),
            "selected_candidates": lock["selected_candidates"],
            "study_references": lock["study_references"],
            "holdout_rows": len(holdout.X),
            "holdout_fraud": int(holdout.y.sum()),
            "evaluation_rows": len(rows),
            "unique_models": len(cache),
            "new_fit_count": 0,
            "test_used": False,
            "development_holdout_evaluated": True,
            "threshold_source": "tuning",
            "holdout_data_sha256": hashes_before,
            "metrics_sha256": sha256_file(metrics_path),
            "versions": get_versions(),
            "predictions": [
                {
                    "model_path": path,
                    "prediction_path": record[
                        "prediction_path"
                    ],
                    "prediction_sha256": record[
                        "prediction_sha256"
                    ],
                }
                for path, record in cache.items()
            ],
        }

        (output_stage / "run_metadata.json").write_text(
            json.dumps(
                metadata,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    print("\nDEVELOPMENT HOLDOUT EVALUATION COMPLETED")
    print(f"Evaluation rows: {len(rows)}")
    print(f"Unique models: {len(cache)}")
    print("New model fits: 0")
    print("Test used: False")
    print(f"Results: {output_dir}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--study-id", required=True)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--check-only", action="store_true")

    args = parser.parse_args()

    run(
        args.study_id,
        args.lock_sha256,
        check_only=args.check_only,
    )


if __name__ == "__main__":
    main()
