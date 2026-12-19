
import pandas as pd
import pytest

from src.models.lightgbm_study import (
    SplitData,
    load_study_config,
    feature_columns,
    fit_lgbm_on_tuning,
)


@pytest.mark.parametrize(
    "experiment_id, expected_count",
    [
        ("FA0", 9),
        ("FA1", 12),
        ("FA2", 12),
        ("FA3", 11),
        ("FA4", 11),
        ("FA5", 19),
    ],
)
def test_feature_count(experiment_id, expected_count):
    config = load_study_config()

    numeric, categorical = feature_columns(
        config,
        experiment_id,
    )

    assert len(numeric + categorical) == expected_count
    assert len(set(numeric + categorical)) == expected_count


def make_synthetic_split(n, prefix):
    config = load_study_config()

    numeric, categorical = feature_columns(config, "FA5")

    X = pd.DataFrame({
        column: [float(i % 11) for i in range(n)]
        for column in numeric
    })

    for column in categorical:
        X[column] = [
            f"{column}_{i % 3}"
            for i in range(n)
        ]

    return SplitData(
        X=X,
        y=pd.Series([i % 2 for i in range(n)]),
        ids=pd.Series(
            [f"{prefix}_{i}" for i in range(n)],
            dtype="string",
        ),
        timestamps=pd.Series(
            pd.date_range(
                "2019-01-01" if prefix == "fit" else "2019-02-01",
                periods=n,
                freq="min",
            )
        ),
    )


def test_feature_ablation_smoke():
    config = load_study_config()

    data = {
        "fit": make_synthetic_split(100, "fit"),
        "tuning": make_synthetic_split(40, "tuning"),
    }

    numeric, categorical = feature_columns(config, "FA5")

    model, predictions, metrics = fit_lgbm_on_tuning(
        config,
        data,
        numeric,
        categorical,
    )

    assert len(predictions) == 40
    assert set(predictions["split"]) == {"tuning"}

    assert predictions["trans_num"].astype("string").equals(
        data["tuning"].ids
    )

    assert 0 <= metrics["average_precision"] <= 1
    assert metrics["fpr"] <= 0.01
    assert metrics["threshold_source"] == "tuning"


def test_tuning_refuses_holdout():
    config = load_study_config()

    numeric, categorical = feature_columns(config, "FA5")

    with pytest.raises(ValueError, match="Holdout"):
        fit_lgbm_on_tuning(
            config,
            {"development_holdout": None},
            numeric,
            categorical,
        )

def test_sensitivity_case_count():
    import yaml

    from src.models.train import build_model
    from src.models.run_sensitivity import (
        SWEEP_PATH,
        make_cases,
    )

    reference = build_model(
        "lgbm",
        seed=42,
        config_path="configs/models/behavioral.yaml",
    ).get_params()

    sweep = yaml.safe_load(
        SWEEP_PATH.read_text(encoding="utf-8")
    )

    cases = make_cases(
        reference,
        sweep["parameters"],
    )

    assert len(cases) == 20
    assert len(set(cases)) == 20

    for parameter, value in cases:
        assert value != reference[parameter]


def test_sensitivity_rejects_missing_reference():
    from src.models.run_sensitivity import make_cases

    reference = {
        "num_leaves": 15,
        "max_depth": -1,
        "learning_rate": 0.05,
        "n_estimators": 100,
        "min_child_samples": 20,
        "reg_lambda": 0,
    }

    sweeps = {
        parameter: [value]
        for parameter, value in reference.items()
    }

    sweeps["num_leaves"] = [7, 31]

    with pytest.raises(ValueError, match="Reference value missing"):
        make_cases(reference, sweeps)

def test_optuna_config():
    from src.models.run_optimization import load_optuna_config

    config = load_optuna_config()

    assert config["optimization"]["n_trials"] == 20
    assert config["optimization"]["seed"] == 42
    assert config["optimization"]["direction"] == "maximize"
    assert config["optimization"]["n_jobs"] == 1


def test_optuna_parameter_constraints():
    from optuna.trial import FixedTrial

    from src.models.run_optimization import (
        load_optuna_config,
        suggest_parameters,
    )

    config = load_optuna_config()

    trial = FixedTrial({
        "max_depth": 3,
        "num_leaves": 8,
        "learning_rate": 0.03,
        "n_estimators": 100,
        "min_child_samples": 100,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
    })

    params = suggest_parameters(
        trial,
        config["search_space"],
    )

    assert len(params) == 7
    assert params["num_leaves"] <= 2 ** params["max_depth"]

@pytest.mark.parametrize(
    "experiment_id, expected_count",
    [
        ("TW0", 9),
        ("TW1", 10),
        ("TW2", 10),
        ("TW3", 10),
        ("TW4", 12),
    ],
)
def test_temporal_window_feature_count(
    experiment_id,
    expected_count,
):
    from src.models.run_temporal_window import (
        window_feature_columns,
    )

    numeric, categorical = window_feature_columns(
        experiment_id
    )

    assert len(numeric + categorical) == expected_count
    assert len(set(numeric + categorical)) == expected_count


def test_temporal_window_reference_reuse():
    from src.models.run_temporal_window import (
        REUSE,
        window_feature_columns,
    )

    config = load_study_config()

    assert REUSE == {
        "TW0": "FA0",
        "TW4": "FA1",
    }

    for tw_id, fa_id in REUSE.items():
        assert window_feature_columns(tw_id) == feature_columns(
            config,
            fa_id,
        )
