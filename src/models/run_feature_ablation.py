
"""Run FA0-FA5 behavioral feature ablation on development tuning."""

import argparse
from importlib.metadata import version
import json
import re
import sys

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

from src.models.run_behavioral import (
    git_info,
    sha256_file,
    stage_publication,
)


EXPERIMENTS = {
    "FA0": "baseline",
    "FA1": "baseline_frequency",
    "FA2": "baseline_amount",
    "FA3": "baseline_temporal",
    "FA4": "baseline_novelty",
    "FA5": "baseline_all_behavioral",
}


def run(run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("Invalid run ID.")

    config = load_study_config()

    expected = {
        "FA0": [],
        "FA1": ["frequency"],
        "FA2": ["amount"],
        "FA3": ["temporal"],
        "FA4": ["novelty"],
        "FA5": ["frequency", "amount", "temporal", "novelty"],
    }

    if config["feature_ablation"] != expected:
        raise ValueError("Unexpected FA experiment mapping.")

    output_dir = (
        ROOT / "results/lightgbm/sparkov"
        / "feature_ablation" / run_id
    )

    artifact_dir = (
        ROOT / "artifacts/models/lightgbm/sparkov"
        / "feature_ablation" / run_id
    )

    reference_path = (
        ROOT / config["experiment"]["reference_config"]
    )

    source_paths = [
        CONFIG_PATH,
        reference_path,
        SPLIT_DIR / "train.parquet",
        FEATURE_DIR / "train.parquet",
        ROOT / "src/models/lightgbm_study.py",
        ROOT / "src/models/run_feature_ablation.py",
    ]

    input_hashes = {
        p.relative_to(ROOT).as_posix(): sha256_file(p)
        for p in source_paths
    }

    commit_hash, git_status = git_info()

    print("Preparing development data ...", flush=True)

    data = load_study_data(
        config,
        include_holdout=False,
    )

    records = []
    model_records = {}

    with stage_publication(
        output_dir,
        artifact_dir,
    ) as (staged_output, staged_artifacts):

        predictions_dir = staged_artifacts / "predictions"
        predictions_dir.mkdir()

        manifest_path = staged_artifacts / "development_manifest.parquet"

        data["development_manifest"].to_parquet(
            manifest_path,
            index=False,
        )

        for experiment_id, feature_set in EXPERIMENTS.items():
            numeric, categorical = feature_columns(
                config,
                experiment_id,
            )

            features = numeric + categorical

            print(
                f"Training {experiment_id}: "
                f"{feature_set} ({len(features)} features)",
                flush=True,
            )

            model, predictions, metrics = fit_lgbm_on_tuning(
                config,
                data,
                numeric,
                categorical,
            )

            row = {
                "experiment_id": experiment_id,
                "model_id": "lgbm",
                "feature_set": feature_set,
                "feature_count": len(features),
                "sampling_strategy": "none",
                "eval_split": "tuning",
                "seed": config["experiment"]["seed"],
                "fit_rows": len(data["fit"].X),
                "tuning_rows": len(data["tuning"].X),
                "split_hash": data["split_hash"],
                "development_split_hash": data["development_split_hash"],
                "commit_hash": commit_hash,
                **metrics,
            }

            records.append(row)

            model_path = staged_artifacts / f"{experiment_id}.joblib"
            prediction_path = (
                predictions_dir / f"{experiment_id}_tuning.csv"
            )

            joblib.dump(model, model_path)

            predictions.to_csv(
                prediction_path,
                index=False,
            )

            model_records[experiment_id] = {
                "features": features,
                "numeric_features": numeric,
                "categorical_features": categorical,
                "params": model.named_steps[
                    "classifier"
                ].get_params(),
                "threshold": metrics["threshold"],
                "threshold_source": "tuning",
                "model_path": (
                    artifact_dir / model_path.name
                ).relative_to(ROOT).as_posix(),
                "model_sha256": sha256_file(model_path),
                "prediction_path": (
                    artifact_dir / "predictions" / prediction_path.name
                ).relative_to(ROOT).as_posix(),
                "prediction_sha256": sha256_file(prediction_path),
            }

            print(
                f"{experiment_id}: "
                f"AP={metrics['average_precision']:.6f}, "
                f"Fit AP={metrics['fit_ap']:.6f}, "
                f"Recall={metrics['recall']:.6f}, "
                f"Time={metrics['train_seconds']:.2f}s",
                flush=True,
            )

            del model, predictions

        table = pd.DataFrame(records)

        baseline_ap = table.loc[
            table["experiment_id"] == "FA0",
            "average_precision",
        ].iloc[0]

        table["delta_ap_vs_fa0"] = (
            table["average_precision"] - baseline_ap
        )

        result_path = staged_output / "feature_ablation.csv"

        table.to_csv(
            result_path,
            index=False,
        )

        for path in source_paths:
            key = path.relative_to(ROOT).as_posix()

            if sha256_file(path) != input_hashes[key]:
                raise ValueError(f"Input changed during run: {key}")

        metadata = {
            "status": "completed",
            "run_id": run_id,
            "analysis": "add_one_group_ablation",
            "dataset": "sparkov",
            "protocol": config["protocol"],
            "split_hash": data["split_hash"],
            "development_split_hash": data["development_split_hash"],
            "cutoff": data["cutoff"],
            "fit_rows": len(data["fit"].X),
            "fit_fraud": int(data["fit"].y.sum()),
            "tuning_rows": len(data["tuning"].X),
            "tuning_fraud": int(data["tuning"].y.sum()),
            "development_holdout_evaluated": False,
            "test_used": False,
            "commit_hash": commit_hash,
            "git_status": git_status,
            "input_hashes": input_hashes,
            "source_hashes": data["source_hashes"],
            "feature_metadata_sha256": data["feature_metadata_sha256"],
            "development_manifest_sha256": sha256_file(manifest_path),
            "metrics_sha256": sha256_file(result_path),
            "versions": {
                "python": sys.version.split()[0],
                **{
                    name: version(name)
                    for name in [
                        "pandas",
                        "numpy",
                        "pyarrow",
                        "scikit-learn",
                        "lightgbm",
                        "joblib",
                    ]
                },
            },
            "models": model_records,
        }

        (staged_output / "run_metadata.json").write_text(
            json.dumps(
                metadata,
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )

    print("\nFEATURE ABLATION COMPLETED", flush=True)
    print(f"Results: {output_dir}", flush=True)
    print(f"Artifacts: {artifact_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Validation-safe LightGBM feature ablation."
    )

    parser.add_argument(
        "--run-id",
        required=True,
        help="Unique run identifier.",
    )

    args = parser.parse_args()
    run(args.run_id)


if __name__ == "__main__":
    main()
