"""IM-03: Controlled scale_pos_weight sensitivity experiment for LightGBM.

Runs CW0 (1.0), CW1 (10.0), CW2 (50.0), CW3 (100.0), CW4 (auto = n_neg / n_pos)
on Sparkov train + natural validation using behavioral_v1 (19 features).
Never reads or touches the test split.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation.metrics import pr_auc as eval_pr_auc
from src.evaluation.metrics import threshold_metrics
from src.evaluation.threshold import load_evaluation_config, threshold_for_fpr
from src.features.behavioral import FEATURES as BEHAVIORAL_FEATURES
from src.imbalance.run_imbalance import _load_sparkov_dataset, _resolve_feature_schema, _validate_splits
from src.models.predict import predict_score, prediction_frame
from src.models.preprocessing import build_preprocessor
from src.models.train import MODEL_CLASSES, load_model_config

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "imbalance" / "class_weight_sensitivity.yaml"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "imbalance" / "class_weight_sensitivity" / "sparkov"

FORBIDDEN_EXPERIMENT_KEYS = {"class_weight", "is_unbalance", "undersampling", "oversampling", "sampling_strategy"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_info() -> tuple[str, str]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return commit, status
    except (subprocess.CalledProcessError, OSError):
        return "unknown", ""


def load_sensitivity_config(path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """Load and validate IM-03 YAML configuration."""
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict) or "experiments" not in cfg:
        raise ValueError("Invalid class-weight sensitivity config: missing 'experiments'.")
    if cfg.get("model_id") != "lgbm":
        raise ValueError("IM-03 only supports model_id='lgbm'.")
    if cfg.get("feature_set") != "behavioral_v1":
        raise ValueError("IM-03 requires feature_set='behavioral_v1'.")

    experiments = cfg["experiments"]
    if not isinstance(experiments, list) or not experiments:
        raise ValueError("'experiments' must be a non-empty list.")

    seen_ids = set()
    for exp in experiments:
        if not isinstance(exp, dict) or "experiment_id" not in exp or "scale_pos_weight" not in exp:
            raise ValueError(f"Invalid experiment entry: {exp}")
        forbidden = FORBIDDEN_EXPERIMENT_KEYS & set(exp.keys())
        if forbidden:
            raise ValueError(f"Forbidden keys in {exp['experiment_id']}: {sorted(forbidden)}")
        exp_id = str(exp["experiment_id"])
        if exp_id in seen_ids:
            raise ValueError(f"Duplicate experiment_id: {exp_id}")
        seen_ids.add(exp_id)

        spw = exp["scale_pos_weight"]
        if spw != "auto":
            val = float(spw)
            if not np.isfinite(val) or val <= 0:
                raise ValueError(f"scale_pos_weight must be 'auto' or positive finite float: {spw}")

    return cfg


def resolve_scale_pos_weight(setting, y_train) -> float:
    """Convert 'auto' or numeric setting into a concrete scale_pos_weight float."""
    if setting == "auto":
        y_arr = np.asarray(y_train)
        n_pos = int((y_arr == 1).sum())
        n_neg = int((y_arr == 0).sum())
        if n_pos == 0:
            raise ValueError("Cannot compute scale_pos_weight='auto' with zero positive samples.")
        return float(n_neg / n_pos)

    val = float(setting)
    if not np.isfinite(val) or val <= 0:
        raise ValueError(f"Invalid scale_pos_weight: {setting}")
    return val


def _map_transformed_to_original(
    name: str,
    numeric_set: set[str],
    categorical_features: list[str],
) -> str:
    if name.startswith("numeric__"):
        col = name[len("numeric__"):]
        if col in numeric_set:
            return col
        return col
    if name.startswith("categorical__"):
        rest = name[len("categorical__"):]
        # Match longest categorical column name prefix followed by "_".
        for col in sorted(categorical_features, key=len, reverse=True):
            prefix = f"{col}_"
            if rest.startswith(prefix):
                return col
        return rest
    return name


def aggregate_feature_importance(
    transformed_names: list[str],
    gain_values: np.ndarray,
    split_values: np.ndarray,
    base_numeric: list[str],
    behavioral_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate LightGBM gain/split importance back to original features and groups."""
    numeric_set = set(base_numeric) | set(behavioral_features)
    behavioral_set = set(behavioral_features)
    cat_set = set(categorical_features)
    all_original = list(base_numeric) + list(behavioral_features) + list(categorical_features)

    gain_map = {col: 0.0 for col in all_original}
    split_map = {col: 0.0 for col in all_original}
    for t_name, g, s in zip(transformed_names, gain_values, split_values):
        orig = _map_transformed_to_original(t_name, numeric_set, categorical_features)
        gain_map[orig] = gain_map.get(orig, 0.0) + float(g)
        split_map[orig] = split_map.get(orig, 0.0) + float(s)

    total_gain = sum(gain_map.values())
    total_split = sum(split_map.values())

    def _group(col: str) -> str:
        if col == "amt":
            return "amt"
        if col in behavioral_set:
            return "behavioral_10"
        if col in cat_set:
            return "categorical"
        return "base_numeric_other"

    rows = []
    for col in all_original:
        g = gain_map[col]
        s = split_map[col]
        rows.append(
            {
                "feature": col,
                "feature_group": _group(col),
                "gain": g,
                "gain_share": (g / total_gain) if total_gain > 0 else 0.0,
                "split": s,
                "split_share": (s / total_split) if total_split > 0 else 0.0,
            }
        )
    by_feature = pd.DataFrame(rows).sort_values("gain", ascending=False, kind="stable").reset_index(drop=True)

    by_group = (
        by_feature.groupby("feature_group", as_index=False)[["gain", "gain_share", "split", "split_share"]]
        .sum()
        .sort_values("gain", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    return by_feature, by_group


def _ensure_output_dir(output_dir: Path, force: bool) -> None:
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {output_dir}")
        if any(output_dir.iterdir()) and not force:
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}. Use --force to overwrite."
            )
    output_dir.mkdir(parents=True, exist_ok=True)


def run_sensitivity_experiment(
    cfg: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    val_ids: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    behavioral_features: list[str],
    output_dir: Path,
    split_hash: str,
    commit_hash: str,
    config_sha256: str,
    model_config_path: Path,
    eval_config_path: Path,
    save_predictions: bool = False,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fit shared preprocessor on train once, then run CW0-CW4 sweep."""
    _ensure_output_dir(output_dir, force=force)

    seed = int(cfg.get("seed", 42))
    model_cfg = load_model_config(model_config_path)
    base_params = dict(model_cfg["models"]["lgbm"])
    base_params["random_state"] = seed
    base_params.pop("class_weight", None)
    base_params.pop("is_unbalance", None)

    eval_cfg = load_evaluation_config(eval_config_path)
    primary_target_fpr = float(eval_cfg["threshold"]["target_fpr"])
    op_cfg = cfg.get("operating_points", {})
    fpr_caps = [float(x) for x in op_cfg.get("fpr_caps", [0.005, 0.01, 0.02])]
    fixed_thresholds = [float(x) for x in op_cfg.get("fixed_thresholds", [0.5])]

    base_numeric = [c for c in numeric_features if c not in set(behavioral_features)]

    X_tr = X_train[numeric_features + categorical_features].copy()
    X_va = X_val[numeric_features + categorical_features].copy()
    for col in categorical_features:
        X_tr[col] = X_tr[col].astype(object).fillna("__MISSING__")
        X_va[col] = X_va[col].astype(object).fillna("__MISSING__")

    y_tr_arr = np.asarray(y_train, dtype=int)
    y_va_arr = np.asarray(y_val, dtype=int)
    train_neg = int((y_tr_arr == 0).sum())
    train_pos = int((y_tr_arr == 1).sum())
    val_pos = int((y_va_arr == 1).sum())
    n_val = len(y_va_arr)

    prep = build_preprocessor(numeric_features=numeric_features, categorical_features=categorical_features)
    t_prep_start = time.perf_counter()
    X_tr_t = prep.fit_transform(X_tr, y_tr_arr)
    prep_seconds = time.perf_counter() - t_prep_start
    X_va_t = prep.transform(X_va)
    transformed_names = prep.get_feature_names_out().tolist()

    main_rows = []
    op_rows = []
    fi_rows = []
    grp_rows = []
    cw0_val_ap = None

    for exp in cfg["experiments"]:
        exp_id = str(exp["experiment_id"])
        spw_setting = exp["scale_pos_weight"]
        spw_actual = resolve_scale_pos_weight(spw_setting, y_tr_arr)

        params = dict(base_params)
        params.pop("class_weight", None)
        params.pop("is_unbalance", None)
        params["scale_pos_weight"] = spw_actual

        clf = MODEL_CLASSES["lgbm"](**params)
        t_fit_start = time.perf_counter()
        clf.fit(X_tr_t, y_tr_arr)
        fit_seconds = time.perf_counter() - t_fit_start
        total_train_seconds = prep_seconds + fit_seconds

        train_scores = predict_score(clf, X_tr_t)
        val_scores = predict_score(clf, X_va_t)

        train_ap = eval_pr_auc(y_tr_arr, train_scores)
        val_ap = eval_pr_auc(y_va_arr, val_scores)
        if cw0_val_ap is None:
            cw0_val_ap = val_ap

        primary_thr = threshold_for_fpr(y_va_arr, val_scores, primary_target_fpr)
        primary_tm = threshold_metrics(y_va_arr, val_scores, primary_thr)

        main_rows.append(
            {
                "experiment_id": exp_id,
                "model_id": "lgbm",
                "feature_set": cfg["feature_set"],
                "scale_pos_weight_setting": str(spw_setting),
                "scale_pos_weight_actual": spw_actual,
                "train_rows": len(y_tr_arr),
                "train_neg": train_neg,
                "train_pos": train_pos,
                "validation_rows": n_val,
                "validation_pos": val_pos,
                "prep_seconds": float(prep_seconds),
                "fit_seconds": float(fit_seconds),
                "total_train_seconds": float(total_train_seconds),
                "train_ap": float(train_ap),
                "validation_ap": float(val_ap),
                "ap_gap_train_minus_val": float(train_ap - val_ap),
                "delta_val_ap_vs_cw0": float(val_ap - cw0_val_ap),
                "rel_val_ap_vs_cw0_pct": float((val_ap - cw0_val_ap) / cw0_val_ap * 100.0) if cw0_val_ap else 0.0,
                "threshold_rule": f"target_fpr={primary_target_fpr}",
                "selected_threshold": float(primary_tm["threshold"]),
                "tp": int(primary_tm["tp"]),
                "fp": int(primary_tm["fp"]),
                "tn": int(primary_tm["tn"]),
                "fn": int(primary_tm["fn"]),
                "recall": float(primary_tm["recall"]),
                "precision": float(primary_tm["precision"]),
                "f1": float(primary_tm["f1"]),
                "fpr": float(primary_tm["fpr"]),
                "alert_rate": float(primary_tm["alert_rate"]),
                "fp_per_10k": float(primary_tm["fp"] / n_val * 10000.0),
                "score_mean": float(np.mean(val_scores)),
                "score_median": float(np.median(val_scores)),
                "score_p95": float(np.quantile(val_scores, 0.95)),
                "score_p99": float(np.quantile(val_scores, 0.99)),
                "score_max": float(np.max(val_scores)),
                "seed": seed,
                "split_hash": split_hash,
                "commit_hash": commit_hash,
                "config_sha256": config_sha256,
            }
        )

        # Multi-threshold operating points on validation.
        for cap in fpr_caps:
            thr = threshold_for_fpr(y_va_arr, val_scores, cap)
            tm = threshold_metrics(y_va_arr, val_scores, thr)
            op_rows.append(
                {
                    "experiment_id": exp_id,
                    "scale_pos_weight_actual": spw_actual,
                    "operating_point": f"fpr_le_{cap * 100:.1f}pct",
                    "threshold": float(tm["threshold"]),
                    "recall": float(tm["recall"]),
                    "precision": float(tm["precision"]),
                    "f1": float(tm["f1"]),
                    "fpr": float(tm["fpr"]),
                    "alert_rate": float(tm["alert_rate"]),
                    "fp_per_10k": float(tm["fp"] / n_val * 10000.0),
                    "tp": int(tm["tp"]),
                    "fp": int(tm["fp"]),
                    "fn": int(tm["fn"]),
                    "tn": int(tm["tn"]),
                }
            )
        for t_fix in fixed_thresholds:
            tm = threshold_metrics(y_va_arr, val_scores, t_fix)
            op_rows.append(
                {
                    "experiment_id": exp_id,
                    "scale_pos_weight_actual": spw_actual,
                    "operating_point": f"fixed_{t_fix:.2f}",
                    "threshold": float(tm["threshold"]),
                    "recall": float(tm["recall"]),
                    "precision": float(tm["precision"]),
                    "f1": float(tm["f1"]),
                    "fpr": float(tm["fpr"]),
                    "alert_rate": float(tm["alert_rate"]),
                    "fp_per_10k": float(tm["fp"] / n_val * 10000.0),
                    "tp": int(tm["tp"]),
                    "fp": int(tm["fp"]),
                    "fn": int(tm["fn"]),
                    "tn": int(tm["tn"]),
                }
            )

        # Feature importance (gain & split) aggregated to original 19 features + 4 groups.
        gain_vals = clf.booster_.feature_importance(importance_type="gain")
        split_vals = clf.booster_.feature_importance(importance_type="split")
        by_feat, by_grp = aggregate_feature_importance(
            transformed_names, gain_vals, split_vals, base_numeric, behavioral_features, categorical_features
        )
        by_feat.insert(0, "scale_pos_weight_actual", spw_actual)
        by_feat.insert(0, "experiment_id", exp_id)
        by_grp.insert(0, "scale_pos_weight_actual", spw_actual)
        by_grp.insert(0, "experiment_id", exp_id)
        fi_rows.append(by_feat)
        grp_rows.append(by_grp)

        if save_predictions:
            pred_df = prediction_frame(clf, X_va_t, val_ids, "lgbm", "validation")
            pred_df.to_csv(output_dir / f"{exp_id}_lgbm_predictions.csv", index=False)

        print(
            f"{exp_id} (spw={spw_actual:.4f}): train_AP={train_ap:.6f}, "
            f"val_AP={val_ap:.6f}, thr={primary_thr:.4f}, fit={fit_seconds:.2f}s",
            flush=True,
        )

    main_df = pd.DataFrame(main_rows)
    op_df = pd.DataFrame(op_rows)
    fi_df = pd.concat(fi_rows, ignore_index=True)
    grp_df = pd.concat(grp_rows, ignore_index=True)

    main_df.to_csv(output_dir / "class_weight_sensitivity.csv", index=False)
    op_df.to_csv(output_dir / "class_weight_operating_points.csv", index=False)
    fi_df.to_csv(output_dir / "class_weight_feature_importance.csv", index=False)
    grp_df.to_csv(output_dir / "class_weight_feature_group_summary.csv", index=False)

    return {
        "main": main_df,
        "operating_points": op_df,
        "feature_importance": fi_df,
        "feature_groups": grp_df,
    }


def run_sanity_checks(main_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compare CW0 vs E6/M2 and CW4 vs E9 against committed reference metrics."""
    refs = cfg.get("sanity_references", {})
    tol = float(refs.get("ap_warn_tolerance", 1.0e-5))
    rows = []

    for exp_id, ref_key in (("CW0", "cw0_reference"), ("CW4", "cw4_reference")):
        ref_cfg = refs.get(ref_key)
        if not ref_cfg:
            continue
        ref_path = ROOT / ref_cfg["metrics_path"]
        ref_df = pd.read_csv(ref_path)
        ref_row = ref_df[ref_df["experiment_id"] == ref_cfg["experiment_id"]].iloc[0]
        cur_row = main_df[main_df["experiment_id"] == exp_id].iloc[0]

        ref_ap = float(ref_row["average_precision"])
        cur_ap = float(cur_row["validation_ap"])
        abs_diff = abs(cur_ap - ref_ap)
        rows_match = (
            int(cur_row["train_rows"]) == int(ref_row["train_rows"])
            and int(cur_row["validation_rows"]) == int(ref_row["validation_rows"])
        )
        hash_match = str(cur_row["split_hash"]) == str(ref_row["split_hash"])
        status = "PASS" if (abs_diff <= tol and rows_match and hash_match) else "WARN"

        rows.append(
            {
                "experiment_id": exp_id,
                "reference_label": ref_cfg["label"],
                "reference_file": ref_cfg["metrics_path"],
                "current_val_ap": cur_ap,
                "reference_val_ap": ref_ap,
                "abs_diff_ap": abs_diff,
                "ap_warn_tolerance": tol,
                "rows_match": rows_match,
                "split_hash_match": hash_match,
                "status": status,
            }
        )

    return pd.DataFrame(rows)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run IM-03 class weight sensitivity sweep.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--save-predictions", action="store_true", default=False)
    parser.add_argument("--force", action="store_true", default=False)
    parser.add_argument("--check-only", action="store_true", default=False)
    return parser


def run() -> None:
    args = _build_parser().parse_args()
    cfg = load_sensitivity_config(args.config)
    model_config_path = ROOT / cfg["model_config_path"]
    eval_config_path = ROOT / cfg["evaluation_config_path"]

    numeric, categorical, _ = _resolve_feature_schema(cfg["feature_set"])
    features = numeric + categorical

    train_df, val_df, manifest, split_hash = _load_sparkov_dataset(cfg["feature_set"])
    _validate_splits(train_df, val_df, features, manifest=manifest, expected_hash=split_hash)

    if args.check_only:
        print(
            f"IM-03 CHECK: PASS (train={len(train_df):,}, val={len(val_df):,}, "
            f"features={len(features)}, split_hash={split_hash})",
            flush=True,
        )
        return

    commit_hash, git_status = git_info()
    config_sha = sha256_file(args.config)
    results = run_sensitivity_experiment(
        cfg=cfg,
        X_train=train_df[features],
        y_train=train_df["is_fraud"].astype(int),
        X_val=val_df[features],
        y_val=val_df["is_fraud"].astype(int),
        val_ids=val_df["trans_num"].reset_index(drop=True),
        numeric_features=numeric,
        categorical_features=categorical,
        behavioral_features=list(BEHAVIORAL_FEATURES),
        output_dir=args.output_dir,
        split_hash=split_hash,
        commit_hash=commit_hash,
        config_sha256=config_sha,
        model_config_path=model_config_path,
        eval_config_path=eval_config_path,
        save_predictions=args.save_predictions,
        force=args.force,
    )

    sanity_df = run_sanity_checks(results["main"], cfg)
    sanity_path = args.output_dir / "sanity_checks.csv"
    sanity_df.to_csv(sanity_path, index=False)

    csv_files = [
        "class_weight_sensitivity.csv",
        "class_weight_operating_points.csv",
        "class_weight_feature_importance.csv",
        "class_weight_feature_group_summary.csv",
        "sanity_checks.csv",
    ]
    metadata = {
        "status": "completed",
        "task": "IM-03",
        "dataset": cfg["dataset"],
        "feature_set": cfg["feature_set"],
        "model_id": cfg["model_id"],
        "seed": int(cfg["seed"]),
        "split_hash": split_hash,
        "commit_hash": commit_hash,
        "git_status": git_status,
        "config_path": str(args.config),
        "config_sha256": config_sha,
        "model_config_path": cfg["model_config_path"],
        "model_config_sha256": sha256_file(model_config_path),
        "evaluation_config_path": cfg["evaluation_config_path"],
        "evaluation_config_sha256": sha256_file(eval_config_path),
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "train_fraud": int(train_df["is_fraud"].sum()),
        "validation_fraud": int(val_df["is_fraud"].sum()),
        "test_touched": False,
        "save_predictions": bool(args.save_predictions),
        "output_sha256": {name: sha256_file(args.output_dir / name) for name in csv_files},
        "versions": {
            "python": sys.version.split()[0],
            "pandas": version("pandas"),
            "numpy": version("numpy"),
            "pyarrow": version("pyarrow"),
            "scikit-learn": version("scikit-learn"),
            "lightgbm": version("lightgbm"),
        },
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"IM-03 RUN COMPLETED -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    run()
