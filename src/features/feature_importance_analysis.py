"""Analyze committed M1-M4 LightGBM feature importance without model training.

The input boundary is intentionally limited to model metadata, validation
metrics, tree importance summaries, and checked-in DA-01/FA-01/TW-01 table
snapshots. This module never loads raw transactions, Parquet, predictions, or
test labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SPLIT_HASH = "aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8"
CONFIG_ORDER = ("M1", "M2", "M3", "M4")
EXPECTED_CONFIGS = {
    "M1": ("baseline_v1", "none", "E3"),
    "M2": ("behavioral_v1", "none", "E6"),
    "M3": ("baseline_v1", "oversampling", "E10"),
    "M4": ("behavioral_v1", "oversampling", "E8"),
}
BEHAVIORAL_GROUPS = {
    "Frequency": ("txn_count_1h", "txn_count_24h", "txn_count_7d"),
    "Amount": ("hist_amt_mean", "hist_amt_std", "amt_ratio"),
    "Temporal": ("txn_recency", "hour_deviation"),
    "Novelty": ("is_new_merchant", "is_new_category"),
}
COMPARISONS = (("M1", "M2"), ("M3", "M4"), ("M1", "M3"), ("M2", "M4"))
FA_GROUPS = {
    "Frequency": ("FA1", "frequency"),
    "Amount": ("FA2", "amount"),
    "Temporal": ("FA3", "temporal"),
    "Novelty": ("FA4", "novelty"),
    "All behavioral": ("FA5", "all"),
}
SOURCE_SNAPSHOTS = {
    "da01_key_findings.csv": {
        "commit": "c6be9cb0c80a361ebd0b17c1009252c05ff7e535",
        "path": "results/features/da01/tables/key_findings.csv",
    },
    "fa01_feature_group_ranking.csv": {
        "commit": "f071e18ddb6c79b90934dd9f1ed75452e48cdba1",
        "path": "results/features/fa01/tables/feature_group_ranking.csv",
    },
    "fa01_group_relationships.csv": {
        "commit": "f071e18ddb6c79b90934dd9f1ed75452e48cdba1",
        "path": "results/features/fa01/tables/da01_ablation_relationship.csv",
    },
    "tw01_temporal_window_ranking.csv": {
        "commit": "8680bb62d06504652ea6df3497fe96a2565a2c6c",
        "path": "results/features/tw01/tables/temporal_window_ranking.csv",
    },
    "tw01_temporal_window_definitions.csv": {
        "commit": "8680bb62d06504652ea6df3497fe96a2565a2c6c",
        "path": "results/features/tw01/tables/temporal_window_definitions.csv",
    },
    "tw01_key_findings.csv": {
        "commit": "8680bb62d06504652ea6df3497fe96a2565a2c6c",
        "path": "results/features/tw01/tables/key_findings.csv",
    },
}
INPUT_NAMES = {
    "importance": "results/evaluation/sparkov/ablation/error_analysis/feature_importance.csv",
    "lock": "results/evaluation/sparkov/ablation/lock.json",
    "validation": "results/evaluation/sparkov/ablation/validation/ablation_validation.csv",
    "evaluation_config": "configs/evaluation.yaml",
    "baseline_model_config": "configs/models/baseline.yaml",
    "behavioral_model_config": "configs/models/behavioral.yaml",
    "feature_config": "configs/base_features.yaml",
    "importance_producer": "src/evaluation/error_analysis.py",
    "ablation_runner": "src/evaluation/run_ablation.py",
}


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def load_experiment_results(root: Path = ROOT) -> dict[str, Any]:
    """Load only the audited M1-M4 summary inputs and committed study snapshots."""
    root = Path(root)
    out = {
        "root": root,
        "evaluation_config": _read_yaml(root / INPUT_NAMES["evaluation_config"]),
        "baseline_model_config": _read_yaml(root / INPUT_NAMES["baseline_model_config"]),
        "behavioral_model_config": _read_yaml(root / INPUT_NAMES["behavioral_model_config"]),
        "feature_config": _read_yaml(root / INPUT_NAMES["feature_config"]),
        "lock": json.loads((root / INPUT_NAMES["lock"]).read_text(encoding="utf-8")),
        "importance": pd.read_csv(root / INPUT_NAMES["importance"]),
        "validation": pd.read_csv(root / INPUT_NAMES["validation"]),
        "snapshots": {},
    }
    snapshot_dir = root / "results" / "features" / "da02" / "inputs"
    for filename in SOURCE_SNAPSHOTS:
        path = snapshot_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing pinned research snapshot: {path}")
        out["snapshots"][filename] = pd.read_csv(path)
    return out


def validate_experiment_protocol(data: dict[str, Any]) -> dict[str, Any]:
    """Check configuration, lock, validation rows, seed, and split identity."""
    cfg = data["evaluation_config"]
    lock = data["lock"]
    configs = cfg.get("ablation", {}).get("configs", {})
    locked = lock.get("models", {})
    validation = data["validation"]
    if set(configs) != set(CONFIG_ORDER) or set(locked) != set(CONFIG_ORDER):
        raise ValueError("Protocol must contain exactly M1-M4 in config and lock.")
    if lock.get("dataset") != "sparkov":
        raise ValueError("The locked dataset is not Sparkov.")
    if lock.get("split_hash") != EXPECTED_SPLIT_HASH:
        raise ValueError("Locked split hash differs from the approved Sprint 1 hash.")
    if lock.get("selected_on") != "validation":
        raise ValueError("The locked protocol did not select on validation.")
    threshold = cfg.get("threshold", {})
    target_fpr = float(threshold.get("target_fpr", np.nan))
    if threshold.get("method") != "target_fpr" or lock.get("threshold_method") != "target_fpr":
        raise ValueError("Threshold method is not target_fpr.")
    if not np.isfinite(target_fpr) or not np.isclose(float(lock.get("target_fpr", np.nan)), target_fpr):
        raise ValueError("Configured and locked target FPR differ.")
    if set(validation["config"]) != set(CONFIG_ORDER) or validation["config"].duplicated().any():
        raise ValueError("Validation table must have one row for each M1-M4.")
    required = {
        "experiment_id", "model_id", "feature_set", "strategy", "split", "n",
        "n_fraud", "pr_auc", "fpr", "train_seconds",
    }
    if not required.issubset(validation.columns):
        raise ValueError(f"Validation table missing columns: {sorted(required - set(validation.columns))}")
    if set(validation["split"]) != {"validation"}:
        raise ValueError("Only validation split rows are accepted for protocol metrics.")

    baseline = data["baseline_model_config"]["experiment"]
    behavioral = data["behavioral_model_config"]["experiment"]
    if baseline.get("dataset") != "sparkov" or behavioral.get("dataset") != "sparkov":
        raise ValueError("Baseline and behavioral model configs must use Sparkov.")
    if baseline.get("seed") != behavioral.get("seed"):
        raise ValueError("Baseline and behavioral model config seeds differ.")
    if data["baseline_model_config"]["models"]["lgbm"] != data["behavioral_model_config"]["models"]["lgbm"]:
        raise ValueError("Baseline and behavioral LightGBM hyperparameters differ.")
    seed = int(baseline["seed"])
    rows = validation.set_index("config")
    for name, expected in EXPECTED_CONFIGS.items():
        feature_set, strategy, experiment_id = expected
        source = configs[name]
        item = locked[name]
        row = rows.loc[name]
        if (source.get("feature_set"), source.get("strategy"), source.get("experiment_id")) != expected:
            raise ValueError(f"{name} config does not match the M1-M4 study definition.")
        if (item.get("feature_set"), item.get("strategy"), item.get("experiment_id")) != expected:
            raise ValueError(f"{name} lock metadata does not match the config.")
        if row["feature_set"] != feature_set or row["strategy"] != strategy or row["experiment_id"] != experiment_id:
            raise ValueError(f"{name} validation row does not match the study definition.")
        if item.get("model_path") is None or not item.get("model_sha256"):
            raise ValueError(f"{name} lock is missing model identity metadata.")
        if row["model_id"] != lock.get("model_A") or lock.get("model_A") != cfg["ablation"].get("model_id"):
            raise ValueError(f"{name} model identity differs between config, lock, and validation.")
        if row["n"] != rows.iloc[0]["n"] or row["n_fraud"] != rows.iloc[0]["n_fraud"]:
            raise ValueError("M1-M4 validation row counts are not consistent.")
        if not np.isclose(float(row["pr_auc"]), float(source["reported_validation_ap"]), atol=1e-12, rtol=0):
            raise ValueError(f"{name} validation AP differs from its reported config value.")
        if not np.isfinite(float(row["train_seconds"])) or float(row["train_seconds"]) < 0:
            raise ValueError(f"{name} training time is missing or invalid.")
    return {
        "dataset": "sparkov",
        "configs": list(CONFIG_ORDER),
        "config_assignments": {
            name: {
                "feature_set": EXPECTED_CONFIGS[name][0],
                "strategy": EXPECTED_CONFIGS[name][1],
                "experiment_id": EXPECTED_CONFIGS[name][2],
            }
            for name in CONFIG_ORDER
        },
        "model_id": str(lock["model_A"]),
        "seed": seed,
        "lightgbm_parameters": data["baseline_model_config"]["models"]["lgbm"],
        "threshold_method": "target_fpr",
        "target_fpr": target_fpr,
        "threshold_selected_on": "validation",
        "split_hash": EXPECTED_SPLIT_HASH,
        "validation_rows": int(rows.iloc[0]["n"]),
        "validation_fraud_rows": int(rows.iloc[0]["n_fraud"]),
        "same_model_hyperparameters": True,
        "model_identity_level": "metadata only; declared binary SHA-256 values exist in lock, binaries were not loaded",
        "test_evaluated_in_source_lock": bool(lock.get("test_evaluated", False)),
        "da02_test_labels_accessed": False,
    }


def validate_feature_groups(data: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """Validate exact baseline and behavioral membership against repo configs."""
    feature_cfg = data["feature_config"]["features"]
    baseline = tuple(feature_cfg["numeric"] + feature_cfg["categorical"])
    behavioral = tuple(feature for group in BEHAVIORAL_GROUPS.values() for feature in group)
    if len(set(baseline)) != len(baseline):
        raise ValueError("Baseline feature config contains duplicate features.")
    if len(set(behavioral)) != len(behavioral):
        raise ValueError("Behavioral group mapping contains duplicate features.")
    if set(baseline) & set(behavioral):
        raise ValueError("Baseline and behavioral feature groups overlap.")
    expected_by_model = {
        "M1": set(baseline),
        "M2": set(baseline) | set(behavioral),
        "M3": set(baseline),
        "M4": set(baseline) | set(behavioral),
    }
    importance = data["importance"]
    required = {"config", "feature", "gain", "gain_share", "split"}
    if not required.issubset(importance.columns):
        raise ValueError(f"Importance source missing columns: {sorted(required - set(importance.columns))}")
    if importance.duplicated(["config", "feature"]).any():
        raise ValueError("Duplicate model/feature rows in importance source.")
    if importance[["feature", "config"]].isna().any().any():
        raise ValueError("Null feature/config in importance source.")
    if set(importance["config"]) != set(CONFIG_ORDER):
        raise ValueError("Importance source must contain exactly M1-M4.")
    if set(importance["feature"]) & {"is_fraud", "trans_num", "label", "target"}:
        raise ValueError("A label or transaction identifier appeared in importance features.")
    for name, expected in expected_by_model.items():
        actual = set(importance.loc[importance["config"] == name, "feature"])
        if actual != expected:
            raise ValueError(
                f"{name} feature membership differs; missing={sorted(expected - actual)}, "
                f"unexpected={sorted(actual - expected)}"
            )
    return {"Baseline": baseline, **{name: tuple(features) for name, features in BEHAVIORAL_GROUPS.items()}}


def normalize_importance(importance: pd.DataFrame) -> pd.DataFrame:
    """Add within-model normalized gain/split shares and stable ranks."""
    frame = importance.copy()
    for column in ("gain", "gain_share", "split"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    values = frame[["gain", "gain_share", "split"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Importance values must be finite and non-negative.")
    pieces = []
    for name in CONFIG_ORDER:
        part = frame.loc[frame["config"] == name].copy()
        total_gain = float(part["gain"].sum())
        total_split = float(part["split"].sum())
        if total_gain <= 0 or total_split <= 0:
            raise ValueError(f"{name} has a zero total gain or split count.")
        calculated_gain_share = part["gain"] / total_gain
        if not np.allclose(part["gain_share"], calculated_gain_share, atol=1e-8, rtol=1e-7):
            raise ValueError(f"{name} source gain_share does not normalize from gain.")
        part["split_share"] = part["split"] / total_split
        part["gain_rank"] = part["gain_share"].rank(method="min", ascending=False).astype(int)
        part["split_rank"] = part["split_share"].rank(method="min", ascending=False).astype(int)
        part["gain_share"] = calculated_gain_share
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True).sort_values(
        ["config", "gain_rank", "feature"], kind="mergesort"
    ).reset_index(drop=True)


def _feature_group_map(groups: dict[str, tuple[str, ...]]) -> dict[str, str]:
    result = {feature: "Baseline" for feature in groups["Baseline"]}
    for group, features in groups.items():
        if group == "Baseline":
            continue
        result.update({feature: group for feature in features})
    return result


def calculate_group_importance(normalized: pd.DataFrame, groups: dict[str, tuple[str, ...]]) -> pd.DataFrame:
    mapping = _feature_group_map(groups)
    frame = normalized.copy()
    frame["feature_group"] = frame["feature"].map(mapping)
    if frame["feature_group"].isna().any():
        raise ValueError("Unmapped model feature in group importance.")
    rows = []
    group_order = ("Baseline", "Frequency", "Amount", "Temporal", "Novelty")
    for model in CONFIG_ORDER:
        model_rows = frame.loc[frame["config"] == model]
        for group in group_order:
            expected_features = groups[group] if group in groups else BEHAVIORAL_GROUPS[group]
            selected = model_rows.loc[model_rows["feature_group"] == group]
            rows.append({
                "config": model,
                "feature_group": group,
                "defined_feature_count": len(expected_features),
                "feature_count_present": int(selected["feature"].nunique()),
                "gain_share_sum": float(selected["gain_share"].sum()),
                "split_share_sum": float(selected["split_share"].sum()),
                "mean_normalized_gain_per_present_feature": (
                    float(selected["gain_share"].sum() / len(selected)) if len(selected) else 0.0
                ),
                "mean_normalized_split_per_present_feature": (
                    float(selected["split_share"].sum() / len(selected)) if len(selected) else 0.0
                ),
            })
    result = pd.DataFrame(rows)
    result["gain_group_rank"] = result.groupby("config")["gain_share_sum"].rank(
        method="min", ascending=False
    ).astype(int)
    result["split_group_rank"] = result.groupby("config")["split_share_sum"].rank(
        method="min", ascending=False
    ).astype(int)
    return result


def calculate_model_comparisons(
    normalized: pd.DataFrame, group_importance: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    by_model = {model: normalized.loc[normalized["config"] == model].set_index("feature") for model in CONFIG_ORDER}
    groups = {model: group_importance.loc[group_importance["config"] == model].set_index("feature_group") for model in CONFIG_ORDER}
    for left, right in COMPARISONS:
        for level, names, source in (
            ("feature", sorted(set(by_model[left].index) | set(by_model[right].index)), by_model),
            ("group", ["Baseline", *BEHAVIORAL_GROUPS], groups),
        ):
            for item in names:
                lhs = source[left].loc[item] if item in source[left].index else None
                rhs = source[right].loc[item] if item in source[right].index else None
                if level == "feature":
                    lg = float(lhs["gain_share"]) if lhs is not None else np.nan
                    rg = float(rhs["gain_share"]) if rhs is not None else np.nan
                    ls = float(lhs["split_share"]) if lhs is not None else np.nan
                    rs = float(rhs["split_share"]) if rhs is not None else np.nan
                    lgr = int(lhs["gain_rank"]) if lhs is not None else np.nan
                    rgr = int(rhs["gain_rank"]) if rhs is not None else np.nan
                    lsr = int(lhs["split_rank"]) if lhs is not None else np.nan
                    rsr = int(rhs["split_rank"]) if rhs is not None else np.nan
                else:
                    lg = float(lhs["gain_share_sum"]) if lhs is not None else 0.0
                    rg = float(rhs["gain_share_sum"]) if rhs is not None else 0.0
                    ls = float(lhs["split_share_sum"]) if lhs is not None else 0.0
                    rs = float(rhs["split_share_sum"]) if rhs is not None else 0.0
                    lgr = rgr = lsr = rsr = np.nan
                rows.append({
                    "comparison": f"{right} minus {left}",
                    "left_model": left,
                    "right_model": right,
                    "comparison_level": level,
                    "item": item,
                    "present_left": lhs is not None,
                    "present_right": rhs is not None,
                    "left_gain_share": lg,
                    "right_gain_share": rg,
                    "gain_share_delta_right_minus_left": rg - lg if np.isfinite(lg) and np.isfinite(rg) else np.nan,
                    "left_split_share": ls,
                    "right_split_share": rs,
                    "split_share_delta_right_minus_left": rs - ls if np.isfinite(ls) and np.isfinite(rs) else np.nan,
                    "left_gain_rank": lgr,
                    "right_gain_rank": rgr,
                    "gain_rank_delta_right_minus_left": rgr - lgr if np.isfinite(lgr) and np.isfinite(rgr) else np.nan,
                    "left_split_rank": lsr,
                    "right_split_rank": rsr,
                    "split_rank_delta_right_minus_left": rsr - lsr if np.isfinite(lsr) and np.isfinite(rsr) else np.nan,
                })
    return pd.DataFrame(rows)


def calculate_baseline_deltas(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Return group-share shifts when behavioral features are added to a baseline."""
    return comparisons.loc[
        (comparisons["comparison_level"] == "group")
        & comparisons["comparison"].isin(("M2 minus M1", "M4 minus M3"))
    ].copy().reset_index(drop=True)


def _da01_excerpt(findings: pd.DataFrame, group: str) -> str:
    if group == "Temporal":
        selected = findings.loc[findings["feature_group"].astype(str).str.startswith("Temporal")]
    else:
        selected = findings.loc[findings["feature_group"].astype(str).str.casefold() == group.casefold()]
    if selected.empty:
        return ""
    return " | ".join(
        f"{row.behavioral_pattern}: rate={float(row.fraud_rate):.4%}"
        for row in selected.head(3).itertuples()
    )


def build_da01_relationship(
    group_importance: pd.DataFrame,
    baseline_deltas: pd.DataFrame,
    snapshots: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Join normalized tree shares to DA-01 association and FA-01 AP deltas."""
    fa_rank = snapshots["fa01_feature_group_ranking.csv"].set_index("experiment_id")
    fa_relation = snapshots["fa01_group_relationships.csv"].set_index("experiment_id")
    da_findings = snapshots["da01_key_findings.csv"]
    by_group = group_importance.set_index(["config", "feature_group"])
    delta = baseline_deltas.set_index(["comparison", "item"])
    rows = []
    for group, (experiment, _) in FA_GROUPS.items():
        relation = fa_relation.loc[experiment]
        rank = fa_rank.loc[experiment]
        if group == "All behavioral":
            selected_groups = list(BEHAVIORAL_GROUPS)
            m2 = group_importance.loc[
                (group_importance["config"] == "M2")
                & group_importance["feature_group"].isin(selected_groups)
            ]
            m4 = group_importance.loc[
                (group_importance["config"] == "M4")
                & group_importance["feature_group"].isin(selected_groups)
            ]
            m1 = group_importance.loc[
                (group_importance["config"] == "M1")
                & group_importance["feature_group"].isin(selected_groups)
            ]
            m3 = group_importance.loc[
                (group_importance["config"] == "M3")
                & group_importance["feature_group"].isin(selected_groups)
            ]
            m2_gain, m4_gain = m2["gain_share_sum"].sum(), m4["gain_share_sum"].sum()
            m2_split, m4_split = m2["split_share_sum"].sum(), m4["split_share_sum"].sum()
            m1_gain, m3_gain = m1["gain_share_sum"].sum(), m3["gain_share_sum"].sum()
            m1_split, m3_split = m1["split_share_sum"].sum(), m3["split_share_sum"].sum()
            excerpts = " | ".join(
                _da01_excerpt(da_findings, name) for name in BEHAVIORAL_GROUPS
            )
        else:
            m2 = by_group.loc[("M2", group)]
            m4 = by_group.loc[("M4", group)]
            m1 = by_group.loc[("M1", group)]
            m3 = by_group.loc[("M3", group)]
            m2_gain, m4_gain = float(m2["gain_share_sum"]), float(m4["gain_share_sum"])
            m2_split, m4_split = float(m2["split_share_sum"]), float(m4["split_share_sum"])
            m1_gain, m3_gain = float(m1["gain_share_sum"]), float(m3["gain_share_sum"])
            m1_split, m3_split = float(m1["split_share_sum"]), float(m3["split_share_sum"])
            excerpts = _da01_excerpt(da_findings, group)
        rows.append({
            "feature_group": group,
            "fa_experiment_id": experiment,
            "fa_tuning_ap": float(rank["average_precision"]),
            "fa_tuning_rank": int(rank["tuning_rank"]),
            "fa_tuning_ap_delta_vs_fa0": float(relation["tuning_ap_delta"]),
            "fa_development_holdout_ap_delta_vs_fa0": float(relation["holdout_ap_delta"]),
            "m2_normalized_gain_share": float(m2_gain),
            "m2_normalized_split_share": float(m2_split),
            "m4_normalized_gain_share": float(m4_gain),
            "m4_normalized_split_share": float(m4_split),
            "m2_minus_m1_gain_share_delta": float(m2_gain - m1_gain),
            "m4_minus_m3_gain_share_delta": float(m4_gain - m3_gain),
            "m2_minus_m1_split_share_delta": float(m2_split - m1_split),
            "m4_minus_m3_split_share_delta": float(m4_split - m3_split),
            "da01_association_excerpt": excerpts,
            "fa_da01_evidence": str(relation["da01_evidence"]),
            "interpretation_limit": (
                "EDA association, normalized tree usage, and ablation AP are distinct descriptive quantities; "
                "none alone establishes causality or independent contribution."
            ),
        })
    return pd.DataFrame(rows)


def build_temporal_window_importance(
    normalized: pd.DataFrame, snapshots: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    definitions = snapshots["tw01_temporal_window_definitions.csv"].set_index("experiment_id")
    ranking = snapshots["tw01_temporal_window_ranking.csv"].set_index("experiment_id")
    features = ("txn_count_1h", "txn_count_24h", "txn_count_7d")
    one_window = set(str(definitions.loc["TW1", "features"]).split(", "))
    combined = set(str(definitions.loc["TW4", "features"]).split(", "))
    if "txn_count_1h" not in one_window or not set(features).issubset(combined):
        raise ValueError("TW-01 window definitions do not match the expected 1h and combined designs.")
    rows = []
    for model in ("M2", "M4"):
        model_rows = normalized.loc[normalized["config"] == model].set_index("feature")
        for feature in features:
            item = model_rows.loc[feature]
            rows.append({
                "config": model,
                "feature": feature,
                "normalized_gain_share": float(item["gain_share"]),
                "normalized_split_share": float(item["split_share"]),
                "gain_rank": int(item["gain_rank"]),
                "split_rank": int(item["split_rank"]),
                "in_tw1_single_1h_design": feature in one_window,
                "in_tw4_combined_window_design": feature in combined,
                "tw1_tuning_ap": float(ranking.loc["TW1", "tuning_ap"]),
                "tw1_development_holdout_ap": float(ranking.loc["TW1", "holdout_ap"]),
                "tw4_tuning_ap": float(ranking.loc["TW4", "tuning_ap"]),
                "tw4_development_holdout_ap": float(ranking.loc["TW4", "holdout_ap"]),
                "comparison_note": "TW-01 AP values are descriptive development results; not used to retune DA-02.",
            })
    return pd.DataFrame(rows)


def build_analysis_tables(data: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    protocol = validate_experiment_protocol(data)
    groups = validate_feature_groups(data)
    normalized = normalize_importance(data["importance"])
    mapping = _feature_group_map(groups)
    normalized["feature_group"] = normalized["feature"].map(mapping)
    normalized["feature_kind"] = np.where(normalized["feature_group"] == "Baseline", "original/baseline", "behavioral")
    normalized["top_15_gain"] = normalized["gain_rank"] <= 15
    normalized["top_15_split"] = normalized["split_rank"] <= 15

    validation = data["validation"].set_index("config")
    for column in ("experiment_id", "model_id", "feature_set", "strategy", "pr_auc", "train_seconds"):
        normalized[f"model_{column}"] = normalized["config"].map(validation[column])
    group_importance = calculate_group_importance(normalized, groups)
    comparisons = calculate_model_comparisons(normalized, group_importance)
    baseline_deltas = calculate_baseline_deltas(comparisons)
    ranking = []
    for kind, share_column, rank_column, raw_column in (
        ("Gain", "gain_share", "gain_rank", "gain"),
        ("Split", "split_share", "split_rank", "split"),
    ):
        for row in normalized.itertuples():
            ranking.append({
                "config": row.config,
                "experiment_id": row.model_experiment_id,
                "importance_kind": kind,
                "rank": int(getattr(row, rank_column)),
                "feature": row.feature,
                "feature_kind": row.feature_kind,
                "feature_group": row.feature_group,
                "raw_importance": float(getattr(row, raw_column)),
                "normalized_share": float(getattr(row, share_column)),
                "rank_within_top_15": int(getattr(row, rank_column)) <= 15,
            })
    ablation_relation = build_da01_relationship(group_importance, baseline_deltas, data["snapshots"])
    temporal_importance = build_temporal_window_importance(normalized, data["snapshots"])

    top_rows = normalized.sort_values(
        ["config", "gain_rank", "feature"], kind="mergesort"
    ).groupby("config", sort=False).head(1)
    split_top = normalized.sort_values(
        ["config", "split_rank", "feature"], kind="mergesort"
    ).groupby("config", sort=False).head(1)
    findings = []
    for row in top_rows.itertuples():
        findings.append({
            "finding_id": f"{row.config.lower()}_top_gain",
            "finding": f"{row.config}: highest normalized Gain is {row.feature} ({row.gain_share:.6f}).",
            "evidence": f"gain_rank={row.gain_rank}; feature_group={row.feature_group}",
            "limit": "Within-model tree-use summary; not causal and not raw-gain comparable across models.",
        })
    for row in split_top.itertuples():
        findings.append({
            "finding_id": f"{row.config.lower()}_top_split",
            "finding": f"{row.config}: highest normalized Split share is {row.feature} ({row.split_share:.6f}).",
            "evidence": f"split_rank={row.split_rank}; feature_group={row.feature_group}",
            "limit": "Split counts describe use frequency, not effect size or independent predictive value.",
        })
    for row in ablation_relation.itertuples():
        findings.append({
            "finding_id": f"fa_{row.fa_experiment_id.lower()}",
            "finding": (
                f"{row.feature_group}: FA tuning AP delta={row.fa_tuning_ap_delta_vs_fa0:.6f}; "
                f"development holdout AP delta={row.fa_development_holdout_ap_delta_vs_fa0:.6f}."
            ),
            "evidence": (
                f"M2 normalized gain share={row.m2_normalized_gain_share:.6f}; "
                f"M4 normalized gain share={row.m4_normalized_gain_share:.6f}."
            ),
            "limit": row.interpretation_limit,
        })
    tables = {
        "feature_importance_by_model": normalized,
        "feature_importance_ranking": pd.DataFrame(ranking),
        "behavioral_group_importance": group_importance,
        "model_importance_comparison": comparisons,
        "ablation_importance_relationship": ablation_relation,
        "temporal_window_importance": temporal_importance,
        "key_findings": pd.DataFrame(findings),
    }
    return tables, protocol


def main() -> None:
    """Generate the seven DA-02 tables from the audited summary inputs."""
    data = load_experiment_results()
    tables, _ = build_analysis_tables(data)
    output = ROOT / "results" / "features" / "da02" / "tables"
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    print(f"Generated {len(tables)} DA-02 tables in {output}")


if __name__ == "__main__":
    main()
