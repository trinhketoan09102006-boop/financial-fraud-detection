
"""Temporal window feature analysis on development tuning data."""

import argparse
import json
import re

import joblib
import pandas as pd

from src.models.lightgbm_study import (
    ROOT,
    CONFIG_PATH,
    SPLIT_DIR,
    FEATURE_DIR,
    load_study_config,
    load_study_data,
    feature_columns,
    fit_lgbm_on_tuning,
)

from src.models.preprocessing import load_feature_columns
from src.models.train import build_model

from src.models.run_sensitivity import (
    load_reference,
    get_versions,
    METRIC_COLUMNS,
)

from src.models.run_behavioral import (
    git_info,
    sha256_file,
    stage_publication,
)


WINDOWS = {
    "TW0": [],
    "TW1": ["txn_count_1h"],
    "TW2": ["txn_count_24h"],
    "TW3": ["txn_count_7d"],
    "TW4": [
        "txn_count_1h",
        "txn_count_24h",
        "txn_count_7d",
    ],
}

REUSE = {
    "TW0": "FA0",
    "TW4": "FA1",
}


def window_feature_columns(experiment_id):
    numeric, categorical = load_feature_columns()

    return (
        list(numeric) + WINDOWS[experiment_id],
        list(categorical),
    )


def run(run_id, fa_run_id):
    for value in [run_id, fa_run_id]:
        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",
            value,
        ):
            raise ValueError("Invalid run ID.")

    config = load_study_config()

    reference_path = (
        ROOT / config["experiment"]["reference_config"]
    )

    reference_params = build_model(
        "lgbm",
        seed=42,
        config_path=reference_path,
    ).get_params()

    fa_dir = (
        ROOT / "results/lightgbm/sparkov"
        / "feature_ablation" / fa_run_id
    )

    output_dir = (
        ROOT / "results/lightgbm/sparkov"
        / "temporal_window" / run_id
    )

    artifact_dir = (
        ROOT / "artifacts/models/lightgbm/sparkov"
        / "temporal_window" / run_id
    )

    source_paths = [
        CONFIG_PATH,
        reference_path,
        SPLIT_DIR / "train.parquet",
        FEATURE_DIR / "train.parquet",
        ROOT / "src/models/lightgbm_study.py",
        ROOT / "src/models/run_temporal_window.py",
        ROOT / "src/models/run_sensitivity.py",
        fa_dir / "feature_ablation.csv",
        fa_dir / "run_metadata.json",
    ]

    input_hashes = {
        p.relative_to(ROOT).as_posix(): sha256_file(p)
        for p in source_paths
    }

    commit_hash, git_status = git_info()

    data = load_study_data(
        config,
        include_holdout=False,
    )

    full_numeric, full_categorical = feature_columns(
        config,
        "FA5",
    )

    # Reuse the existing protocol and input integrity checks.
    load_reference(
        fa_dir,
        data,
        config,
        full_numeric + full_categorical,
        reference_params,
    )

    fa_metadata = json.loads(
        (fa_dir / "run_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    fa_table = pd.read_csv(
        fa_dir / "feature_ablation.csv"
    )

    records = []
    model_records = {}

    with stage_publication(
        output_dir,
        artifact_dir,
    ) as (staged_output, staged_artifacts):

        predictions_dir = staged_artifacts / "predictions"
        predictions_dir.mkdir()

        for experiment_id in WINDOWS:
            numeric, categorical = window_feature_columns(
                experiment_id
            )

            features = numeric + categorical

            if experiment_id in REUSE:
                fa_id = REUSE[experiment_id]

                record = dict(
                    fa_metadata["models"][fa_id]
                )

                if (
                    record["features"] != features
                    or record["params"] != reference_params
                    or record["threshold_source"] != "tuning"
                ):
                    raise ValueError(
                        f"Reference mismatch: {fa_id}"
                    )

                for path_key, hash_key in [
                    ("model_path", "model_sha256"),
                    ("prediction_path", "prediction_sha256"),
                ]:
                    if (
                        sha256_file(ROOT / record[path_key])
                        != record[hash_key]
                    ):
                        raise ValueError(
                            f"Artifact mismatch: {fa_id}"
                        )

                rows = fa_table.loc[
                    fa_table["experiment_id"] == fa_id
                ]

                if len(rows) != 1:
                    raise ValueError(f"Invalid reference: {fa_id}")

                source = rows.iloc[0]

                if (
                    source["eval_split"] != "tuning"
                    or source["sampling_strategy"] != "none"
                    or source["development_split_hash"]
                    != data["development_split_hash"]
                ):
                    raise ValueError(
                        f"Evaluation mismatch: {fa_id}"
                    )

                metrics = {
                    key: source[key]
                    for key in METRIC_COLUMNS
                }

                run_source = f"reused_{fa_id}"

                print(
                    f"{experiment_id}: reusing {fa_id}",
                    flush=True,
                )

            else:
                print(
                    f"Training {experiment_id}: "
                    f"{WINDOWS[experiment_id]}",
                    flush=True,
                )

                model, predictions, metrics = fit_lgbm_on_tuning(
                    config,
                    data,
                    numeric,
                    categorical,
                )

                params = model.named_steps[
                    "classifier"
                ].get_params()

                if params != reference_params:
                    raise ValueError(
                        "Unexpected model parameters."
                    )

                model_path = (
                    staged_artifacts / f"{experiment_id}.joblib"
                )

                prediction_path = (
                    predictions_dir
                    / f"{experiment_id}_tuning.csv"
                )

                joblib.dump(model, model_path)

                predictions.to_csv(
                    prediction_path,
                    index=False,
                )

                record = {
                    "features": features,
                    "numeric_features": numeric,
                    "categorical_features": categorical,
                    "params": params,
                    "threshold": metrics["threshold"],
                    "threshold_source": "tuning",
                    "model_path": (
                        artifact_dir / model_path.name
                    ).relative_to(ROOT).as_posix(),
                    "model_sha256": sha256_file(model_path),
                    "prediction_path": (
                        artifact_dir / "predictions"
                        / prediction_path.name
                    ).relative_to(ROOT).as_posix(),
                    "prediction_sha256": sha256_file(
                        prediction_path
                    ),
                }

                run_source = "trained"

                del model, predictions

            record["config_path"] = (
                reference_path.relative_to(ROOT).as_posix()
            )

            record["config_sha256"] = sha256_file(
                reference_path
            )

            model_records[experiment_id] = record

            records.append({
                "experiment_id": experiment_id,
                "model_id": "lgbm",
                "window_features": ",".join(
                    WINDOWS[experiment_id]
                ),
                "feature_count": len(features),
                "run_source": run_source,
                "eval_split": "tuning",
                "sampling_strategy": "none",
                "seed": 42,
                "fit_rows": len(data["fit"].X),
                "tuning_rows": len(data["tuning"].X),
                "split_hash": data["split_hash"],
                "development_split_hash": (
                    data["development_split_hash"]
                ),
                **metrics,
            })

            print(
                f"{experiment_id}: "
                f"AP={metrics['average_precision']:.6f}",
                flush=True,
            )

        table = pd.DataFrame(records)

        baseline_ap = table.loc[
            table["experiment_id"] == "TW0",
            "average_precision",
        ].iloc[0]

        table["delta_ap_vs_tw0"] = (
            table["average_precision"] - baseline_ap
        )

        result_path = staged_output / "temporal_window.csv"

        table.to_csv(result_path, index=False)

        for path in source_paths:
            key = path.relative_to(ROOT).as_posix()

            if sha256_file(path) != input_hashes[key]:
                raise ValueError(f"Input changed: {key}")

        metadata = {
            "status": "completed",
            "run_id": run_id,
            "analysis": "temporal_window",
            "protocol": config["protocol"],
            "windows": WINDOWS,
            "reused_experiments": REUSE,
            "new_fit_count": 3,
            "split_hash": data["split_hash"],
            "development_split_hash": (
                data["development_split_hash"]
            ),
            "cutoff": data["cutoff"],
            "fit_rows": len(data["fit"].X),
            "tuning_rows": len(data["tuning"].X),
            "development_holdout_evaluated": False,
            "test_used": False,
            "commit_hash": commit_hash,
            "git_status": git_status,
            "input_hashes": input_hashes,
            "source_hashes": data["source_hashes"],
            "versions": get_versions(),
            "metrics_sha256": sha256_file(result_path),
            "models": model_records,
        }

        (staged_output / "run_metadata.json").write_text(
            json.dumps(
                metadata,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

    print("TEMPORAL WINDOW ANALYSIS COMPLETED")
    print(f"Results: {output_dir}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--run-id", required=True)

    parser.add_argument(
        "--fa-run-id",
        default="fa_tuning_v1",
    )

    args = parser.parse_args()

    run(args.run_id, args.fa_run_id)


if __name__ == "__main__":
    main()
