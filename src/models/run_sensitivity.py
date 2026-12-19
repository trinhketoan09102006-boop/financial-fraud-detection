
"""One-factor-at-a-time LightGBM sensitivity on tuning data only."""

import argparse
from copy import deepcopy
from importlib.metadata import version
import json
import re
import sys

import joblib
import pandas as pd
import yaml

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

from src.models.train import (
    build_model,
    load_model_config,
)

from src.models.run_behavioral import (
    git_info,
    sha256_file,
    stage_publication,
)


SWEEP_PATH = ROOT / "configs/models/lightgbm_sensitivity.yaml"

METRIC_COLUMNS = [
    "average_precision",
    "fit_ap",
    "ap_gap",
    "precision",
    "recall",
    "f1",
    "fpr",
    "alert_rate",
    "threshold",
    "target_fpr",
    "threshold_source",
    "train_seconds",
    "roc_auc",
    "tp",
    "fp",
    "tn",
    "fn",
]


def make_cases(reference_params, sweeps):
    """Generate unique OFAT cases, excluding reference duplicates."""
    allowed = {
        "num_leaves",
        "max_depth",
        "learning_rate",
        "n_estimators",
        "min_child_samples",
        "reg_lambda",
    }

    if set(sweeps) != allowed:
        raise ValueError("Unexpected sensitivity parameters.")

    cases = []

    for parameter, values in sweeps.items():
        reference_value = reference_params[parameter]

        if reference_value not in values:
            raise ValueError(
                f"Reference value missing: {parameter}"
            )

        for value in dict.fromkeys(values):
            if value != reference_value:
                cases.append((parameter, value))

    return cases


def get_versions():
    return {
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
    }


def load_reference(
    fa_dir,
    data,
    config,
    features,
    reference_params,
):
    """Verify and reuse the completed FA5 reference."""
    metadata = json.loads(
        (fa_dir / "run_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        metadata["status"] != "completed"
        or metadata["test_used"] is not False
        or metadata["development_holdout_evaluated"] is not False
    ):
        raise ValueError("Invalid FA reference status.")

    for key in [
        "split_hash",
        "development_split_hash",
        "source_hashes",
        "feature_metadata_sha256",
    ]:
        if metadata[key] != data[key]:
            raise ValueError(f"FA reference mismatch: {key}")

    if metadata["protocol"] != config["protocol"]:
        raise ValueError("FA protocol mismatch.")

    if metadata["versions"] != get_versions():
        raise ValueError("Runtime environment differs from FA.")

    shared_paths = [
        CONFIG_PATH,
        ROOT / config["experiment"]["reference_config"],
        SPLIT_DIR / "train.parquet",
        FEATURE_DIR / "train.parquet",
        ROOT / "src/models/lightgbm_study.py",
    ]

    for path in shared_paths:
        key = path.relative_to(ROOT).as_posix()

        if (
            metadata["input_hashes"][key]
            != sha256_file(path)
        ):
            raise ValueError(
                f"FA reference input changed: {key}"
            )

    csv_path = fa_dir / "feature_ablation.csv"

    if sha256_file(csv_path) != metadata["metrics_sha256"]:
        raise ValueError("FA metrics checksum mismatch.")

    record = metadata["models"]["FA5"]

    if record["features"] != features:
        raise ValueError("FA5 feature schema mismatch.")

    if record["params"] != reference_params:
        raise ValueError("FA5 model parameters mismatch.")

    for path_key, hash_key in [
        ("model_path", "model_sha256"),
        ("prediction_path", "prediction_sha256"),
    ]:
        if sha256_file(ROOT / record[path_key]) != record[hash_key]:
            raise ValueError(
                f"FA5 artifact checksum mismatch: {path_key}"
            )

    table = pd.read_csv(csv_path)

    reference = table.loc[
        table["experiment_id"] == "FA5"
    ]

    if len(reference) != 1:
        raise ValueError("Expected exactly one FA5 reference.")

    row = reference.iloc[0]

    if (
        row["eval_split"] != "tuning"
        or row["fit_rows"] != len(data["fit"].X)
        or row["tuning_rows"] != len(data["tuning"].X)
        or row["sampling_strategy"] != "none"
    ):
        raise ValueError("FA5 evaluation protocol mismatch.")

    metrics = {
        key: row[key]
        for key in METRIC_COLUMNS
    }

    return metrics, record


def run(run_id, fa_run_id):
    for value in [run_id, fa_run_id]:
        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",
            value,
        ):
            raise ValueError("Invalid run ID.")

    config = load_study_config()

    sweep_config = yaml.safe_load(
        SWEEP_PATH.read_text(encoding="utf-8")
    )

    if sweep_config["method"] != "one_factor_at_a_time":
        raise ValueError("Unexpected sensitivity method.")

    reference_path = (
        ROOT / config["experiment"]["reference_config"]
    )

    reference_yaml = load_model_config(reference_path)

    reference_params = build_model(
        "lgbm",
        seed=42,
        config_path=reference_path,
    ).get_params()

    cases = make_cases(
        reference_params,
        sweep_config["parameters"],
    )

    print(f"New OFAT configurations: {len(cases)}")

    output_dir = (
        ROOT / "results/lightgbm/sparkov"
        / "sensitivity" / run_id
    )

    artifact_dir = (
        ROOT / "artifacts/models/lightgbm/sparkov"
        / "sensitivity" / run_id
    )

    fa_dir = (
        ROOT / "results/lightgbm/sparkov"
        / "feature_ablation" / fa_run_id
    )

    source_paths = [
        CONFIG_PATH,
        SWEEP_PATH,
        reference_path,
        SPLIT_DIR / "train.parquet",
        FEATURE_DIR / "train.parquet",
        ROOT / "src/models/lightgbm_study.py",
        ROOT / "src/models/run_sensitivity.py",
        fa_dir / "feature_ablation.csv",
        fa_dir / "run_metadata.json",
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

    numeric, categorical = feature_columns(config, "FA5")
    features = numeric + categorical

    reference_metrics, reference_record = load_reference(
        fa_dir,
        data,
        config,
        features,
        reference_params,
    )

    baseline_ap = reference_metrics["average_precision"]

    print(
        f"FA5 reference verified: AP={baseline_ap:.6f}",
        flush=True,
    )

    common = {
        "model_id": "lgbm",
        "feature_set": "behavioral_v1",
        "feature_count": len(features),
        "sampling_strategy": "none",
        "eval_split": "tuning",
        "seed": 42,
        "fit_rows": len(data["fit"].X),
        "tuning_rows": len(data["tuning"].X),
        "split_hash": data["split_hash"],
        "development_split_hash": data["development_split_hash"],
    }

    records = [{
        "experiment_id": "S00",
        "parameter": "reference",
        "parameter_value": "",
        "reference_value": "",
        "run_source": "reused_FA5",
        **common,
        **reference_metrics,
    }]

    model_records = {
        "S00": {
            **reference_record,
            "reused_from": fa_dir.relative_to(ROOT).as_posix(),
            "config_path": reference_path.relative_to(ROOT).as_posix(),
            "config_sha256": sha256_file(reference_path),
        }
    }

    with stage_publication(
        output_dir,
        artifact_dir,
    ) as (staged_output, staged_artifacts):

        configs_dir = staged_artifacts / "configs"
        predictions_dir = staged_artifacts / "predictions"

        configs_dir.mkdir()
        predictions_dir.mkdir()

        for index, (parameter, value) in enumerate(cases, start=1):
            experiment_id = f"S{index:02d}"

            print(
                f"Training {experiment_id}: "
                f"{parameter}={value}",
                flush=True,
            )

            trial_config = deepcopy(reference_yaml)

            trial_config["models"]["lgbm"][parameter] = value

            config_path = configs_dir / f"{experiment_id}.yaml"

            config_path.write_text(
                yaml.safe_dump(
                    trial_config,
                    sort_keys=False,
                ),
                encoding="utf-8",
            )

            model, predictions, metrics = fit_lgbm_on_tuning(
                config,
                data,
                numeric,
                categorical,
                model_config_path=config_path,
            )

            actual_params = model.named_steps[
                "classifier"
            ].get_params()

            expected_params = dict(reference_params)
            expected_params[parameter] = value

            if actual_params != expected_params:
                raise ValueError(
                    "OFAT changed more than one parameter."
                )

            records.append({
                "experiment_id": experiment_id,
                "parameter": parameter,
                "parameter_value": value,
                "reference_value": reference_params[parameter],
                "run_source": "trained",
                **common,
                **metrics,
            })

            model_path = (
                staged_artifacts / f"{experiment_id}.joblib"
            )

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
                "params": actual_params,
                "threshold": metrics["threshold"],
                "threshold_source": "tuning",
                "config_path": (
                    artifact_dir / "configs" / config_path.name
                ).relative_to(ROOT).as_posix(),
                "config_sha256": sha256_file(config_path),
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
                f"Gap={metrics['ap_gap']:.6f}, "
                f"Time={metrics['train_seconds']:.2f}s",
                flush=True,
            )

            del model, predictions

        table = pd.DataFrame(records)

        table["delta_ap_vs_reference"] = (
            table["average_precision"] - baseline_ap
        )

        result_path = staged_output / "sensitivity.csv"

        table.to_csv(result_path, index=False)

        for path in source_paths:
            key = path.relative_to(ROOT).as_posix()

            if sha256_file(path) != input_hashes[key]:
                raise ValueError(f"Input changed: {key}")

        metadata = {
            "status": "completed",
            "run_id": run_id,
            "method": "one_factor_at_a_time",
            "reference_experiment": "FA5",
            "reference_ap": float(baseline_ap),
            "reference_params": reference_params,
            "new_fit_count": len(cases),
            "protocol": config["protocol"],
            "split_hash": data["split_hash"],
            "development_split_hash": data["development_split_hash"],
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

    print("PARAMETER SENSITIVITY COMPLETED", flush=True)
    print(f"Results: {output_dir}", flush=True)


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
