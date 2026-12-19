
"""Optuna optimization using only development fit and tuning data."""

import argparse
from copy import deepcopy
import json
import re
import time

import joblib
import optuna
import pandas as pd
import yaml

from lightgbm.basic import LightGBMError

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

from src.models.run_sensitivity import (
    get_versions,
    load_reference,
    METRIC_COLUMNS,
)

from src.models.run_behavioral import (
    git_info,
    sha256_file,
    stage_publication,
)


OPTUNA_PATH = ROOT / "configs/models/lightgbm_optuna.yaml"


class TrialFitError(RuntimeError):
    """A failed model-fit trial."""


def load_optuna_config():
    config = yaml.safe_load(
        OPTUNA_PATH.read_text(encoding="utf-8")
    )

    settings = config["optimization"]

    expected = {
        "sampler": "tpe",
        "direction": "maximize",
        "objective": "average_precision",
        "seed": 42,
        "n_trials": 20,
        "timeout_seconds": 7200,
        "n_jobs": 1,
    }

    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(f"Optimization setting mismatch: {key}")

    expected_parameters = {
        "num_leaves",
        "max_depth",
        "learning_rate",
        "n_estimators",
        "min_child_samples",
        "reg_alpha",
        "reg_lambda",
    }

    if set(config["search_space"]) != expected_parameters:
        raise ValueError("Invalid Optuna search space.")

    return config


def suggest_parameters(trial, space):
    """Suggest parameters with a depth/leaves constraint."""

    depth = trial.suggest_int(
        "max_depth",
        space["max_depth"]["low"],
        space["max_depth"]["high"],
    )

    max_leaves = min(
        space["num_leaves"]["high"],
        2 ** depth,
    )

    return {
        "max_depth": depth,
        "num_leaves": trial.suggest_int(
            "num_leaves",
            space["num_leaves"]["low"],
            max_leaves,
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            space["learning_rate"]["low"],
            space["learning_rate"]["high"],
            log=True,
        ),
        "n_estimators": trial.suggest_int(
            "n_estimators",
            space["n_estimators"]["low"],
            space["n_estimators"]["high"],
        ),
        "min_child_samples": trial.suggest_int(
            "min_child_samples",
            space["min_child_samples"]["low"],
            space["min_child_samples"]["high"],
        ),
        "reg_alpha": trial.suggest_float(
            "reg_alpha",
            space["reg_alpha"]["low"],
            space["reg_alpha"]["high"],
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda",
            space["reg_lambda"]["low"],
            space["reg_lambda"]["high"],
        ),
    }


def run(run_id, fa_run_id):
    for value in [run_id, fa_run_id]:
        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",
            value,
        ):
            raise ValueError("Invalid run ID.")

    config = load_study_config()
    optuna_config = load_optuna_config()

    settings = optuna_config["optimization"]
    space = optuna_config["search_space"]

    reference_path = (
        ROOT / config["experiment"]["reference_config"]
    )

    reference_yaml = load_model_config(reference_path)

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
        / "optimization" / run_id
    )

    artifact_dir = (
        ROOT / "artifacts/models/lightgbm/sparkov"
        / "optimization" / run_id
    )

    source_paths = [
        CONFIG_PATH,
        OPTUNA_PATH,
        reference_path,
        SPLIT_DIR / "train.parquet",
        FEATURE_DIR / "train.parquet",
        ROOT / "requirements.txt",
        ROOT / "src/models/lightgbm_study.py",
        ROOT / "src/models/run_sensitivity.py",
        ROOT / "src/models/run_optimization.py",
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

    reference_ap = float(
        reference_metrics["average_precision"]
    )

    print(
        f"FA5 reference verified: AP={reference_ap:.6f}",
        flush=True,
    )

    sampler = optuna.samplers.TPESampler(
        seed=settings["seed"]
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
    )

    best_ap = float("-inf")
    best_record = None
    best_metrics = None

    with stage_publication(
        output_dir,
        artifact_dir,
    ) as (staged_output, staged_artifacts):

        configs_dir = staged_artifacts / "configs"
        configs_dir.mkdir()

        best_model_path = staged_artifacts / "best_model.joblib"
        best_prediction_path = (
            staged_artifacts / "best_tuning_predictions.csv"
        )

        def objective(trial):
            nonlocal best_ap, best_record, best_metrics

            params = suggest_parameters(trial, space)

            trial_yaml = deepcopy(reference_yaml)

            trial_yaml["models"]["lgbm"].update(params)

            trial_config_path = (
                configs_dir / f"trial_{trial.number:03d}.yaml"
            )

            trial_config_path.write_text(
                yaml.safe_dump(
                    trial_yaml,
                    sort_keys=False,
                ),
                encoding="utf-8",
            )

            try:
                model, predictions, metrics = fit_lgbm_on_tuning(
                    config,
                    data,
                    numeric,
                    categorical,
                    model_config_path=trial_config_path,
                )

            except (ValueError, LightGBMError) as error:
                trial.set_user_attr(
                    "error",
                    f"{type(error).__name__}: {error}",
                )

                raise TrialFitError(str(error)) from error

            actual_params = model.named_steps[
                "classifier"
            ].get_params()

            expected_params = dict(reference_params)
            expected_params.update(params)

            if actual_params != expected_params:
                raise RuntimeError(
                    "Unexpected effective model parameters."
                )

            ap = float(metrics["average_precision"])

            trial.set_user_attr("metrics", metrics)

            if ap > best_ap:
                joblib.dump(model, best_model_path)

                predictions.to_csv(
                    best_prediction_path,
                    index=False,
                )

                best_ap = ap
                best_metrics = dict(metrics)

                best_record = {
                    "trial_number": trial.number,
                    "features": features,
                    "numeric_features": numeric,
                    "categorical_features": categorical,
                    "trial_params": params,
                    "params": actual_params,
                    "threshold": metrics["threshold"],
                    "threshold_source": "tuning",
                    "config_path": (
                        artifact_dir / "configs"
                        / trial_config_path.name
                    ).relative_to(ROOT).as_posix(),
                    "config_sha256": sha256_file(trial_config_path),
                    "model_path": (
                        artifact_dir / best_model_path.name
                    ).relative_to(ROOT).as_posix(),
                    "model_sha256": sha256_file(best_model_path),
                    "prediction_path": (
                        artifact_dir / best_prediction_path.name
                    ).relative_to(ROOT).as_posix(),
                    "prediction_sha256": sha256_file(
                        best_prediction_path
                    ),
                }

            return ap

        started = time.perf_counter()

        study.optimize(
            objective,
            n_trials=settings["n_trials"],
            timeout=settings["timeout_seconds"],
            n_jobs=1,
            catch=(TrialFitError,),
        )

        elapsed = time.perf_counter() - started

        trial_records = []

        for trial in study.trials:
            trial_records.append({
                "trial_number": trial.number,
                "state": trial.state.name,
                "objective_ap": trial.value,
                "duration_seconds": (
                    trial.duration.total_seconds()
                    if trial.duration is not None
                    else None
                ),
                "error": trial.user_attrs.get("error", ""),
                **trial.params,
                **trial.user_attrs.get("metrics", {}),
            })

        trials_path = staged_output / "trials.csv"

        pd.DataFrame(trial_records).to_csv(
            trials_path,
            index=False,
        )

        complete_count = sum(
            t.state == optuna.trial.TrialState.COMPLETE
            for t in study.trials
        )

        failed_count = sum(
            t.state == optuna.trial.TrialState.FAIL
            for t in study.trials
        )

        metadata = {
            "status": (
                "completed" if complete_count else "failed"
            ),
            "run_id": run_id,
            "method": "optuna_tpe",
            "reference_experiment": "FA5",
            "reference_ap": reference_ap,
            "optimization_config": optuna_config,
            "protocol": config["protocol"],
            "split_hash": data["split_hash"],
            "development_split_hash": (
                data["development_split_hash"]
            ),
            "cutoff": data["cutoff"],
            "fit_rows": len(data["fit"].X),
            "tuning_rows": len(data["tuning"].X),
            "development_holdout_evaluated": False,
            "test_used": False,
            "completed_trials": complete_count,
            "failed_trials": failed_count,
            "total_trials": len(study.trials),
            "optimization_seconds": elapsed,
            "commit_hash": commit_hash,
            "git_status": git_status,
            "input_hashes": input_hashes,
            "source_hashes": data["source_hashes"],
            "feature_metadata_sha256": (
                data["feature_metadata_sha256"]
            ),
            "versions": {
                **get_versions(),
                "optuna": optuna.__version__,
            },
            "trials_sha256": sha256_file(trials_path),
            "models": {
                "reference": {
                    **reference_record,
                    "config_path": (
                        reference_path.relative_to(ROOT).as_posix()
                    ),
                    "config_sha256": sha256_file(reference_path),
                }
            },
        }

        if complete_count:
            if study.best_trial.number != best_record["trial_number"]:
                raise ValueError("Best trial artifact mismatch.")

            best_params_path = staged_output / "best_params.json"

            best_params_path.write_text(
                json.dumps(
                    {
                        "trial_number": study.best_trial.number,
                        "tuning_ap": best_ap,
                        "trial_params": study.best_params,
                        "effective_params": best_record["params"],
                        "threshold": best_record["threshold"],
                        "threshold_source": "tuning",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            comparison = pd.DataFrame([
                {
                    "experiment_id": "FA5",
                    **reference_metrics,
                },
                {
                    "experiment_id": "OPTUNA_BEST",
                    **{
                        key: best_metrics[key]
                        for key in METRIC_COLUMNS
                    },
                },
            ])

            comparison["eval_split"] = "tuning"
            comparison["sampling_strategy"] = "none"
            comparison["feature_set"] = "behavioral_v1"
            comparison["delta_ap_vs_reference"] = (
                comparison["average_precision"] - reference_ap
            )

            comparison_path = staged_output / "comparison.csv"

            comparison.to_csv(
                comparison_path,
                index=False,
            )

            metadata["best_trial"] = study.best_trial.number
            metadata["best_ap"] = best_ap
            metadata["models"]["optuna_best"] = best_record

            metadata["best_params_sha256"] = sha256_file(
                best_params_path
            )

            metadata["comparison_sha256"] = sha256_file(
                comparison_path
            )

        for path in source_paths:
            key = path.relative_to(ROOT).as_posix()

            if sha256_file(path) != input_hashes[key]:
                raise ValueError(f"Input changed: {key}")

        (staged_output / "run_metadata.json").write_text(
            json.dumps(
                metadata,
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )

    if not complete_count:
        raise RuntimeError(
            "No successful trial. See trials.csv and metadata."
        )

    print("\nOPTUNA OPTIMIZATION COMPLETED", flush=True)
    print(f"Completed trials: {complete_count}")
    print(f"Failed trials: {failed_count}")
    print(f"Reference AP: {reference_ap:.6f}")
    print(f"Best AP: {best_ap:.6f}")
    print(f"Best parameters: {study.best_params}")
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
