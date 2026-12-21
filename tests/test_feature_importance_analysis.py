from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.feature_importance_analysis import (
    BEHAVIORAL_GROUPS,
    EXPECTED_CONFIGS,
    EXPECTED_SPLIT_HASH,
    INPUT_NAMES,
    ROOT,
    build_analysis_tables,
    calculate_baseline_deltas,
    calculate_group_importance,
    normalize_importance,
    validate_experiment_protocol,
    validate_feature_groups,
)


def _fixture() -> dict:
    baseline_features = ["amt", "category"]
    importance_rows = []
    configs = {}
    locked_models = {}
    validation_rows = []
    for index, (name, (feature_set, strategy, experiment_id)) in enumerate(EXPECTED_CONFIGS.items(), start=1):
        features = list(baseline_features)
        if feature_set == "behavioral_v1":
            features += [feature for group in BEHAVIORAL_GROUPS.values() for feature in group]
        gains = np.arange(1, len(features) + 1, dtype=float)
        for feature, gain, split in zip(features, gains, np.arange(1, len(features) + 1)):
            importance_rows.append({
                "config": name, "feature": feature, "gain": gain,
                "gain_share": gain / gains.sum(), "split": int(split),
            })
        configs[name] = {
            "feature_set": feature_set, "strategy": strategy, "experiment_id": experiment_id,
            "reported_validation_ap": 0.5,
        }
        locked_models[name] = {
            "feature_set": feature_set, "strategy": strategy, "experiment_id": experiment_id,
            "model_path": f"model/{name}.joblib", "model_sha256": "a" * 64,
        }
        validation_rows.append({
            "config": name, "experiment_id": experiment_id, "model_id": "lgbm",
            "feature_set": feature_set, "strategy": strategy, "split": "validation",
            "n": 10, "n_fraud": 2, "pr_auc": 0.5, "fpr": 0.01, "train_seconds": float(index),
        })

    fa_groups = {"FA1": "frequency", "FA2": "amount", "FA3": "temporal", "FA4": "novelty", "FA5": "all"}
    snapshots = {
        "da01_key_findings.csv": pd.DataFrame([
            {"feature_group": name, "behavioral_pattern": f"{name} pattern", "fraud_rate": 0.02}
            for name in ("Frequency", "Amount", "Temporal baseline", "Novelty")
        ]),
        "fa01_feature_group_ranking.csv": pd.DataFrame([
            {"experiment_id": name, "average_precision": 0.6, "tuning_rank": rank}
            for rank, name in enumerate(("FA5", "FA1", "FA4", "FA3", "FA2", "FA0"), start=1)
        ]),
        "fa01_group_relationships.csv": pd.DataFrame([
            {"experiment_id": exp, "group": group, "da01_evidence": f"{group} DA-01 evidence",
             "tuning_ap_delta": 0.01, "holdout_ap_delta": 0.005}
            for exp, group in fa_groups.items()
        ]),
        "tw01_temporal_window_definitions.csv": pd.DataFrame([
            {"experiment_id": "TW1", "features": "amt, txn_count_1h"},
            {"experiment_id": "TW4", "features": "amt, txn_count_1h, txn_count_24h, txn_count_7d"},
        ]),
        "tw01_temporal_window_ranking.csv": pd.DataFrame([
            {"experiment_id": "TW1", "tuning_ap": 0.7, "holdout_ap": 0.71},
            {"experiment_id": "TW4", "tuning_ap": 0.72, "holdout_ap": 0.73},
        ]),
        "tw01_key_findings.csv": pd.DataFrame([{"finding": "descriptive"}]),
    }
    return {
        "evaluation_config": {
            "threshold": {"method": "target_fpr", "target_fpr": 0.01},
            "ablation": {"model_id": "lgbm", "configs": configs},
        },
        "baseline_model_config": {
            "experiment": {"dataset": "sparkov", "seed": 42},
            "models": {"lgbm": {"n_estimators": 10, "random_state": 42}},
        },
        "behavioral_model_config": {
            "experiment": {"dataset": "sparkov", "seed": 42},
            "models": {"lgbm": {"n_estimators": 10, "random_state": 42}},
        },
        "feature_config": {"features": {"numeric": ["amt"], "categorical": ["category"]}},
        "lock": {
            "dataset": "sparkov", "split_hash": EXPECTED_SPLIT_HASH, "selected_on": "validation",
            "threshold_method": "target_fpr", "target_fpr": 0.01, "model_A": "lgbm",
            "models": locked_models, "test_evaluated": True,
        },
        "importance": pd.DataFrame(importance_rows),
        "validation": pd.DataFrame(validation_rows),
        "snapshots": snapshots,
    }


def test_protocol_accepts_locked_m1_m4_validation_metadata():
    protocol = validate_experiment_protocol(_fixture())
    assert protocol["model_id"] == "lgbm"
    assert protocol["seed"] == 42
    assert protocol["split_hash"] == EXPECTED_SPLIT_HASH
    assert protocol["threshold_selected_on"] == "validation"
    assert protocol["da02_test_labels_accessed"] is False


def test_protocol_rejects_a_strategy_mismatch():
    data = _fixture()
    data["lock"]["models"]["M3"]["strategy"] = "none"
    with pytest.raises(ValueError, match="M3 lock metadata"):
        validate_experiment_protocol(data)


def test_protocol_rejects_split_hash_mismatch():
    data = _fixture()
    data["lock"]["split_hash"] = "0" * 64
    with pytest.raises(ValueError, match="split hash"):
        validate_experiment_protocol(data)


def test_feature_membership_is_exact_for_all_four_models():
    groups = validate_feature_groups(_fixture())
    assert len(groups["Baseline"]) == 2
    assert sum(map(len, (groups[name] for name in BEHAVIORAL_GROUPS))) == 10


def test_feature_membership_rejects_duplicate_rows():
    data = _fixture()
    data["importance"] = pd.concat([data["importance"], data["importance"].iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate model/feature"):
        validate_feature_groups(data)


def test_normalized_gain_and_split_shares_sum_to_one_per_model():
    normalized = normalize_importance(_fixture()["importance"])
    assert np.allclose(normalized.groupby("config")["gain_share"].sum(), 1.0)
    assert np.allclose(normalized.groupby("config")["split_share"].sum(), 1.0)


def test_normalization_rejects_zero_gain_denominator():
    importance = _fixture()["importance"]
    importance.loc[importance["config"] == "M1", "gain"] = 0
    importance.loc[importance["config"] == "M1", "gain_share"] = 0
    with pytest.raises(ValueError, match="zero total gain"):
        normalize_importance(importance)


def test_group_totals_and_per_feature_means_are_distinct():
    data = _fixture()
    normalized = normalize_importance(data["importance"])
    groups = validate_feature_groups(data)
    result = calculate_group_importance(normalized, groups)
    row = result.loc[(result["config"] == "M2") & (result["feature_group"] == "Frequency")].iloc[0]
    assert row["defined_feature_count"] == 3
    assert row["feature_count_present"] == 3
    assert row["gain_share_sum"] > row["mean_normalized_gain_per_present_feature"]


def test_analysis_tables_keep_fa_ap_and_window_sources_separate():
    tables, protocol = build_analysis_tables(_fixture())
    relation = tables["ablation_importance_relationship"]
    amount = relation.loc[relation["feature_group"] == "Amount"].iloc[0]
    assert amount["fa_tuning_ap_delta_vs_fa0"] == pytest.approx(0.01)
    temporal = tables["temporal_window_importance"]
    assert len(temporal) == 6
    assert temporal["in_tw1_single_1h_design"].sum() == 2
    assert temporal["in_tw4_combined_window_design"].all()
    assert protocol["split_hash"] == EXPECTED_SPLIT_HASH


def test_source_allowlist_excludes_raw_data_and_locked_test_results():
    names = set(INPUT_NAMES.values())
    assert not any(path.startswith("data/raw/") for path in names)
    assert not any("test/" in path or "test_results" in path for path in names)
    assert ROOT / "results" / "features" / "da02" in ROOT.parents or (
        ROOT / "results" / "features" / "da02"
    ).is_relative_to(ROOT)
