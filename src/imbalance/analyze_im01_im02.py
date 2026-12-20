"""Read-only analysis script for IM-01 (imbalanced data) and IM-02 (methods).

Reads committed metrics, split metadata, validation predictions, and feature
analysis artifacts. Never trains models, modifies data, or selects thresholds
on the test split.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.metrics import pr_auc as eval_pr_auc
from src.evaluation.metrics import roc_auc as eval_roc_auc
from src.evaluation.metrics import threshold_metrics
from src.evaluation.threshold import threshold_for_fpr

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "imbalance" / "analysis"
TARGET_FPR = 0.01

BASE_FEATURES = {
    "amt",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "age_at_transaction",
    "merchant_distance_km",
    "merchant",
    "category",
}


def compute_class_stats(split_name: str, n_neg: int, n_pos: int) -> dict:
    """Compute imbalance metrics and all-zero dummy classifier Accuracy Paradox stats."""
    if n_neg < 0 or n_pos < 0:
        raise ValueError("Counts must be non-negative.")
    total = int(n_neg + n_pos)
    if total == 0:
        raise ValueError("Total count must be positive.")

    fraud_rate = float(n_pos / total)
    non_fraud_rate = float(n_neg / total)
    ir = float(n_neg / n_pos) if n_pos > 0 else float("inf")
    ir_label = f"1:{ir:.2f}" if np.isfinite(ir) else "undefined"

    return {
        "split": split_name,
        "total": total,
        "fraud": int(n_pos),
        "non_fraud": int(n_neg),
        "fraud_rate": fraud_rate,
        "fraud_rate_pct": fraud_rate * 100.0,
        "non_fraud_rate": non_fraud_rate,
        "non_fraud_rate_pct": non_fraud_rate * 100.0,
        "imbalance_ratio": ir,
        "ir_label": ir_label,
        "dummy_all_zero_accuracy": non_fraud_rate,
        "dummy_all_zero_accuracy_pct": non_fraud_rate * 100.0,
        "dummy_all_zero_recall": 0.0,
    }


def compute_metric_sensitivity(
    scenario: str,
    n_total: int,
    fraud_rate: float,
    recall: float,
    fpr: float,
) -> dict:
    """Compute expected confusion counts and base-rate effect on Precision/Alert Rate."""
    if n_total <= 0 or not (0 < fraud_rate < 1):
        raise ValueError("n_total must be > 0 and fraud_rate must be in (0, 1).")
    if not (0 <= recall <= 1 and 0 <= fpr <= 1):
        raise ValueError("recall and fpr must be in [0, 1].")

    n_pos = n_total * fraud_rate
    n_neg = n_total - n_pos
    tp = n_pos * recall
    fn = n_pos - tp
    fp = n_neg * fpr
    tn = n_neg - fp

    alerts = tp + fp
    precision = tp / alerts if alerts > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    alert_rate = alerts / n_total
    accuracy = (tp + tn) / n_total

    return {
        "scenario": scenario,
        "n_total": int(n_total),
        "fraud_rate": float(fraud_rate),
        "fraud_rate_pct": float(fraud_rate * 100.0),
        "recall": float(recall),
        "fpr": float(fpr),
        "expected_pos": float(n_pos),
        "expected_neg": float(n_neg),
        "tp": float(tp),
        "fn": float(fn),
        "fp": float(fp),
        "tn": float(tn),
        "precision": float(precision),
        "precision_pct": float(precision * 100.0),
        "f1": float(f1),
        "alert_rate": float(alert_rate),
        "alert_rate_pct": float(alert_rate * 100.0),
        "accuracy": float(accuracy),
        "accuracy_pct": float(accuracy * 100.0),
    }


def _read_validation_labels() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data" / "splits" / "validation.parquet", columns=["trans_num", "is_fraud"])
    df["trans_num"] = df["trans_num"].astype(str)
    df["is_fraud"] = df["is_fraud"].astype(int)
    return df


def _eval_validation_prediction(pred_path: Path, val_labels: pd.DataFrame, target_fpr: float = TARGET_FPR) -> dict:
    preds = pd.read_csv(pred_path, dtype={"trans_num": str})
    merged = val_labels.merge(preds[["trans_num", "score"]], on="trans_num", how="inner", validate="one_to_one")
    if len(merged) != len(val_labels):
        raise ValueError(f"ID alignment mismatch for {pred_path}: {len(merged)} vs {len(val_labels)}")
    y = merged["is_fraud"].to_numpy()
    s = merged["score"].to_numpy(dtype=float)
    thr = threshold_for_fpr(y, s, target_fpr)
    tm = threshold_metrics(y, s, thr)
    return {
        "pr_auc": eval_pr_auc(y, s),
        "roc_auc": eval_roc_auc(y, s),
        **tm,
    }


def build_class_distribution_table() -> pd.DataFrame:
    split_summary = pd.read_csv(ROOT / "results" / "eda" / "split_summary.csv")
    class_dist = pd.read_csv(ROOT / "results" / "eda" / "class_distribution.csv")

    by_split = {r["split"]: r for _, r in split_summary.iterrows()}
    train_r, val_r, test_r = by_split["train"], by_split["validation"], by_split["test"]

    # Cross-check fraudTrain.csv == train + validation, fraudTest.csv == test.
    ft = class_dist[class_dist["dataset"] == "fraudTrain.csv"].iloc[0]
    ftest = class_dist[class_dist["dataset"] == "fraudTest.csv"].iloc[0]
    assert int(ft["total"]) == int(train_r["rows"] + val_r["rows"])
    assert int(ft["fraud"]) == int(train_r["fraud"] + val_r["fraud"])
    assert int(ftest["total"]) == int(test_r["rows"])
    assert int(ftest["fraud"]) == int(test_r["fraud"])

    # Cross-check split parquets directly on labels only.
    for split_name, expected in (("train", train_r), ("validation", val_r), ("test", test_r)):
        pq = pd.read_parquet(ROOT / "data" / "splits" / f"{split_name}.parquet", columns=["is_fraud"])
        assert len(pq) == int(expected["rows"])
        assert int((pq["is_fraud"] == 1).sum()) == int(expected["fraud"])
        assert int((pq["is_fraud"] == 0).sum()) == int(expected["normal"])

    rows = [
        {
            **compute_class_stats(
                "full_dataset",
                int(ft["normal"] + ftest["normal"]),
                int(ft["fraud"] + ftest["fraud"]),
            ),
            "timestamp_min": train_r["timestamp_min"],
            "timestamp_max": test_r["timestamp_max"],
            "unique_cards": "",
        },
        {
            **compute_class_stats("fraudTrain_csv", int(ft["normal"]), int(ft["fraud"])),
            "timestamp_min": train_r["timestamp_min"],
            "timestamp_max": val_r["timestamp_max"],
            "unique_cards": int(ft["unique_cards"]),
        },
    ]
    for s_name in ("train", "validation", "test"):
        r = by_split[s_name]
        rows.append(
            {
                **compute_class_stats(s_name, int(r["normal"]), int(r["fraud"])),
                "timestamp_min": r["timestamp_min"],
                "timestamp_max": r["timestamp_max"],
                "unique_cards": int(r["unique_cards"]),
            }
        )
    return pd.DataFrame(rows)


def build_metric_sensitivity_table(dist_df: pd.DataFrame) -> pd.DataFrame:
    rates = {r["split"]: float(r["fraud_rate"]) for _, r in dist_df.iterrows()}
    rows = []

    for split_name in ("train", "validation", "test"):
        n_total = int(dist_df.loc[dist_df["split"] == split_name, "total"].iloc[0])
        for fpr in (0.005, 0.01, 0.02):
            rows.append(
                compute_metric_sensitivity(
                    f"sparkov_{split_name}_actual",
                    n_total,
                    rates[split_name],
                    recall=0.95,
                    fpr=fpr,
                )
            )

    for label, rate in (
        ("hypothetical_0.1pct", 0.001),
        ("sparkov_test_100k", rates["test"]),
        ("sparkov_train_100k", rates["train"]),
        ("sparkov_val_100k", rates["validation"]),
        ("hypothetical_1pct", 0.01),
        ("hypothetical_5pct", 0.05),
    ):
        for fpr in (0.005, 0.01, 0.02, 0.05):
            rows.append(compute_metric_sensitivity(label, 100_000, rate, recall=0.95, fpr=fpr))

    return pd.DataFrame(rows)


def build_im02_method_comparison(val_labels: pd.DataFrame) -> pd.DataFrame:
    abl_val = pd.read_csv(ROOT / "results" / "evaluation" / "sparkov" / "ablation" / "validation" / "ablation_validation.csv")
    abl_test = pd.read_csv(ROOT / "results" / "evaluation" / "sparkov" / "ablation" / "test" / "ablation_test.csv")
    eval_val = pd.read_csv(ROOT / "results" / "evaluation" / "sparkov" / "validation" / "validation_metrics.csv")
    beh_metrics = pd.read_csv(ROOT / "results" / "imbalance" / "sparkov" / "behavioral_v1" / "metrics.csv")
    beh_counts = pd.read_csv(ROOT / "results" / "imbalance" / "sparkov" / "behavioral_v1" / "sample_counts.csv")
    base_old_metrics = pd.read_csv(ROOT / "results" / "imbalance" / "sparkov" / "metrics.csv")
    base_old_counts = pd.read_csv(ROOT / "results" / "imbalance" / "sparkov" / "sample_counts.csv")
    base_metrics = pd.read_csv(ROOT / "results" / "baseline" / "sparkov" / "metrics.csv")
    beh_none_metrics = pd.read_csv(ROOT / "results" / "behavioral" / "sparkov" / "metrics.csv")
    lr_metrics = pd.read_csv(ROOT / "results" / "imbalance" / "sparkov_lr" / "metrics.csv")
    rf_metrics = pd.read_csv(ROOT / "results" / "imbalance" / "sparkov_rf" / "metrics.csv")

    abl_val_map = {r["experiment_id"]: r for _, r in abl_val.iterrows()}
    beh_cnt_map = {r["experiment_id"]: r for _, r in beh_counts.iterrows()}
    eval_val_map = {r["run_id"]: r for _, r in eval_val.iterrows()}
    base_old_cnt_map = {r["strategy"]: r for _, r in base_old_counts.iterrows()}

    base_ref_lgbm = float(base_metrics.loc[base_metrics["model_id"] == "lgbm", "average_precision"].iloc[0])
    beh_ref_lgbm = float(beh_none_metrics.loc[beh_none_metrics["model_id"] == "lgbm", "average_precision"].iloc[0])
    base_ref_lr = float(base_metrics.loc[base_metrics["model_id"] == "lr", "average_precision"].iloc[0])
    base_ref_rf = float(base_metrics.loc[base_metrics["model_id"] == "rf", "average_precision"].iloc[0])

    split_meta = json.loads((ROOT / "data" / "splits" / "split_metadata.json").read_text(encoding="utf-8"))
    split_hash = split_meta["split_hash"]

    rows: list[dict] = []

    # 1. Official Validation E3 (M1), E6 (M2), E10 (M3), E8 (M4) from locked ablation_validation.csv
    for exp_id, ref_exp, ref_ap, src_file in (
        ("E3", "E3", base_ref_lgbm, "results/evaluation/sparkov/ablation/validation/ablation_validation.csv"),
        ("E6", "E6", beh_ref_lgbm, "results/evaluation/sparkov/ablation/validation/ablation_validation.csv"),
        ("E10", "E3", base_ref_lgbm, "results/evaluation/sparkov/ablation/validation/ablation_validation.csv"),
        ("E8", "E6", beh_ref_lgbm, "results/evaluation/sparkov/ablation/validation/ablation_validation.csv"),
    ):
        r = abl_val_map[exp_id]
        after_total = int(r["train_rows_after_balancing"])
        if r["strategy"] == "oversampling":
            c = beh_cnt_map["E8"]
            before_total, before_neg, before_pos = int(c["before_total"]), int(c["before_neg"]), int(c["before_pos"])
            after_neg, after_pos = int(c["after_neg"]), int(c["after_pos"])
            orig_fit = float(
                beh_metrics.loc[beh_metrics["experiment_id"] == "E8", "train_seconds"].iloc[0]
                if exp_id == "E8"
                else pd.read_csv(ROOT / "results" / "imbalance" / "sparkov" / "baseline_v1" / "metrics.csv")["train_seconds"].iloc[0]
            )
            commit = str(beh_metrics.loc[beh_metrics["experiment_id"] == "E8", "commit_hash"].iloc[0])
        else:
            before_total, before_neg, before_pos = 1037340, 1031372, 5968
            after_neg, after_pos = 1031372, 5968
            orig_fit = float(r["train_seconds"])
            commit = str(
                base_metrics.loc[base_metrics["model_id"] == "lgbm", "commit_hash"].iloc[0]
                if exp_id == "E3"
                else beh_none_metrics.loc[beh_none_metrics["model_id"] == "lgbm", "commit_hash"].iloc[0]
            )
        rows.append(
            {
                "experiment_id": exp_id,
                "config": r["config"],
                "model_id": r["model_id"],
                "feature_set": r["feature_set"],
                "strategy": r["strategy"],
                "eval_split": "validation",
                "source_group": "official_e1_e10",
                "threshold_source": "ablation_locked_val_fpr_0.01",
                "before_total": before_total,
                "before_neg": before_neg,
                "before_pos": before_pos,
                "after_total": after_total,
                "after_neg": after_neg,
                "after_pos": after_pos,
                "train_seconds": orig_fit,
                "pr_auc": float(r["pr_auc"]),
                "roc_auc": float(r["roc_auc"]),
                "threshold": float(r["threshold"]),
                "recall": float(r["recall"]),
                "precision": float(r["precision"]),
                "f1": float(r["f1"]),
                "fpr": float(r["fpr"]),
                "alert_rate": float(r["alert_rate"]),
                "delta_ap_vs_ref": float(r["pr_auc"]) - ref_ap,
                "ref_experiment": ref_exp,
                "commit_hash": commit,
                "split_hash": split_hash,
                "source_file": src_file,
            }
        )

    # 2. Official Validation E7 (undersampling) and E9 (class_weight) on behavioral_v1
    for exp_id, strategy in (("E7", "undersampling"), ("E9", "class_weight")):
        m = beh_metrics.loc[beh_metrics["experiment_id"] == exp_id].iloc[0]
        c = beh_cnt_map[exp_id]
        pred_path = ROOT / "results" / "imbalance" / "sparkov" / "behavioral_v1" / f"lgbm_{strategy}_predictions.csv"
        ev = _eval_validation_prediction(pred_path, val_labels, TARGET_FPR)
        rows.append(
            {
                "experiment_id": exp_id,
                "config": "",
                "model_id": "lgbm",
                "feature_set": "behavioral_v1",
                "strategy": strategy,
                "eval_split": "validation",
                "source_group": "official_e1_e10",
                "threshold_source": "derived_from_val_preds_fpr_0.01",
                "before_total": int(c["before_total"]),
                "before_neg": int(c["before_neg"]),
                "before_pos": int(c["before_pos"]),
                "after_total": int(c["after_total"]),
                "after_neg": int(c["after_neg"]),
                "after_pos": int(c["after_pos"]),
                "train_seconds": float(m["train_seconds"]),
                "pr_auc": float(m["average_precision"]),
                "roc_auc": float(ev["roc_auc"]),
                "threshold": float(ev["threshold"]),
                "recall": float(ev["recall"]),
                "precision": float(ev["precision"]),
                "f1": float(ev["f1"]),
                "fpr": float(ev["fpr"]),
                "alert_rate": float(ev["alert_rate"]),
                "delta_ap_vs_ref": float(m["average_precision"]) - beh_ref_lgbm,
                "ref_experiment": "E6",
                "commit_hash": str(m["commit_hash"]),
                "split_hash": str(m["split_hash"]),
                "source_file": "results/imbalance/sparkov/behavioral_v1/metrics.csv",
            }
        )

    # 3. Locked Test M1-M4 (read-only from ablation_test.csv)
    for _, r in abl_test.iterrows():
        exp_id = str(r["experiment_id"])
        ref_exp = "E3" if r["feature_set"] == "baseline_v1" else "E6"
        ref_test_ap = float(
            abl_test.loc[abl_test["experiment_id"] == ref_exp, "pr_auc"].iloc[0]
        )
        rows.append(
            {
                "experiment_id": exp_id,
                "config": r["config"],
                "model_id": r["model_id"],
                "feature_set": r["feature_set"],
                "strategy": r["strategy"],
                "eval_split": "test_locked",
                "source_group": "ablation_test_locked",
                "threshold_source": str(r["threshold_source"]),
                "before_total": 1037340,
                "before_neg": 1031372,
                "before_pos": 5968,
                "after_total": 1134509 if r["strategy"] == "oversampling" else 1037340,
                "after_neg": 1031372,
                "after_pos": 103137 if r["strategy"] == "oversampling" else 5968,
                "train_seconds": np.nan,
                "pr_auc": float(r["pr_auc"]),
                "roc_auc": float(r["roc_auc"]),
                "threshold": float(r["threshold"]),
                "recall": float(r["recall"]),
                "precision": float(r["precision"]),
                "f1": float(r["f1"]),
                "fpr": float(r["fpr"]),
                "alert_rate": float(r["alert_rate"]),
                "delta_ap_vs_ref": float(r["pr_auc"]) - ref_test_ap,
                "ref_experiment": ref_exp,
                "commit_hash": "",
                "split_hash": split_hash,
                "source_file": "results/evaluation/sparkov/ablation/test/ablation_test.csv",
            }
        )

    # 4. Legacy baseline_v1 imbalance run (separate from official E7-E10)
    for _, m in base_old_metrics.iterrows():
        strat = str(m["strategy"])
        c = base_old_cnt_map[strat]
        ev = eval_val_map[f"lgbm_{strat}"]
        rows.append(
            {
                "experiment_id": f"LEGACY_BASE_{strat}",
                "config": "",
                "model_id": "lgbm",
                "feature_set": "baseline_v1",
                "strategy": strat,
                "eval_split": "validation",
                "source_group": "legacy_baseline_imbalance",
                "threshold_source": "validation_metrics_fpr_0.01",
                "before_total": int(c["before_total"]),
                "before_neg": int(c["before_neg"]),
                "before_pos": int(c["before_pos"]),
                "after_total": int(c["after_total"]),
                "after_neg": int(c["after_neg"]),
                "after_pos": int(c["after_pos"]),
                "train_seconds": float(m["train_seconds"]),
                "pr_auc": float(m["average_precision"]),
                "roc_auc": float(ev["roc_auc"]),
                "threshold": float(ev["threshold"]),
                "recall": float(ev["recall"]),
                "precision": float(ev["precision"]),
                "f1": float(ev["f1"]),
                "fpr": float(ev["fpr"]),
                "alert_rate": float(ev["alert_rate"]),
                "delta_ap_vs_ref": float(m["average_precision"]) - base_ref_lgbm,
                "ref_experiment": "E3",
                "commit_hash": str(m["commit_hash"]),
                "split_hash": str(m["split_hash"]),
                "source_file": "results/imbalance/sparkov/metrics.csv",
            }
        )

    # 5. Supplemental LR and RF on baseline_v1
    for df_m, ref_exp, ref_ap, src in (
        (lr_metrics, "E1", base_ref_lr, "results/imbalance/sparkov_lr/metrics.csv"),
        (rf_metrics, "E2", base_ref_rf, "results/imbalance/sparkov_rf/metrics.csv"),
    ):
        for _, m in df_m.iterrows():
            rows.append(
                {
                    "experiment_id": f"SUPP_{str(m['model_id']).upper()}_{m['strategy']}",
                    "config": "",
                    "model_id": str(m["model_id"]),
                    "feature_set": str(m["feature_set"]),
                    "strategy": str(m["strategy"]),
                    "eval_split": "validation",
                    "source_group": "supplemental_lr_rf",
                    "threshold_source": "",
                    "before_total": 1037340,
                    "before_neg": 1031372,
                    "before_pos": 5968,
                    "after_total": int(m["resampled_train_rows"]),
                    "after_neg": np.nan,
                    "after_pos": np.nan,
                    "train_seconds": float(m["train_seconds"]),
                    "pr_auc": float(m["average_precision"]),
                    "roc_auc": np.nan,
                    "threshold": np.nan,
                    "recall": np.nan,
                    "precision": np.nan,
                    "f1": np.nan,
                    "fpr": np.nan,
                    "alert_rate": np.nan,
                    "delta_ap_vs_ref": float(m["average_precision"]) - ref_ap,
                    "ref_experiment": ref_exp,
                    "commit_hash": str(m["commit_hash"]),
                    "split_hash": str(m["split_hash"]),
                    "source_file": src,
                }
            )

    return pd.DataFrame(rows)


def build_behavioral_vs_baseline_effect() -> pd.DataFrame:
    abl_val = pd.read_csv(ROOT / "results" / "evaluation" / "sparkov" / "ablation" / "validation" / "ablation_validation.csv")
    abl_test = pd.read_csv(ROOT / "results" / "evaluation" / "sparkov" / "ablation" / "test" / "ablation_test.csv")
    rq = pd.read_csv(ROOT / "results" / "evaluation" / "sparkov" / "ablation" / "test" / "rq_comparisons.csv")
    fi = pd.read_csv(ROOT / "results" / "evaluation" / "sparkov" / "ablation" / "error_analysis" / "feature_importance.csv")

    val_ap = {r["config"]: float(r["pr_auc"]) for _, r in abl_val.iterrows()}
    test_ap = {r["config"]: float(r["pr_auc"]) for _, r in abl_test.iterrows()}

    gain_share_beh = {}
    for cfg in ("M1", "M2", "M3", "M4"):
        sub = fi[fi["config"] == cfg]
        gain_share_beh[cfg] = float(sub.loc[~sub["feature"].isin(BASE_FEATURES), "gain_share"].sum())

    rq_pr = rq[rq["metric"] == "pr_auc"].set_index("rq")
    rows = []
    for rq_id, base_cfg, cmp_cfg, desc in (
        ("RQ1a", "M1", "M2", "behavioral_v1 vs baseline_v1 (no balancing)"),
        ("RQ1b", "M3", "M4", "behavioral_v1 vs baseline_v1 (with oversampling)"),
        ("RQ2a", "M1", "M3", "oversampling vs none on baseline_v1"),
        ("RQ2b", "M2", "M4", "oversampling vs none on behavioral_v1"),
        ("RQ3", "M1", "M4", "behavioral_v1 + oversampling vs baseline none"),
    ):
        r = rq_pr.loc[rq_id]
        rows.append(
            {
                "rq": rq_id,
                "baseline_config": base_cfg,
                "compared_config": cmp_cfg,
                "comparison": desc,
                "val_ap_baseline": val_ap[base_cfg],
                "val_ap_compared": val_ap[cmp_cfg],
                "val_ap_diff": val_ap[cmp_cfg] - val_ap[base_cfg],
                "test_ap_baseline": test_ap[base_cfg],
                "test_ap_compared": test_ap[cmp_cfg],
                "test_ap_diff": test_ap[cmp_cfg] - test_ap[base_cfg],
                "test_ci_low": float(r["ci_low"]),
                "test_ci_high": float(r["ci_high"]),
                "share_b_better": float(r["share_b_better"]),
                "significant_95": bool(r["significant_95"]),
                "beh_gain_share_baseline": gain_share_beh[base_cfg],
                "beh_gain_share_compared": gain_share_beh[cmp_cfg],
            }
        )
    return pd.DataFrame(rows)


def plot_split_distribution(dist_df: pd.DataFrame, out_path: Path) -> None:
    sub = dist_df[dist_df["split"].isin(["train", "validation", "test"])].copy()
    labels = ["Train", "Validation", "Test"]
    x = np.arange(len(labels))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    b1 = ax1.bar(x - w / 2, sub["non_fraud"], w, label="Non-fraud (0)", color="#4C78A8")
    b2 = ax1.bar(x + w / 2, sub["fraud"], w, label="Fraud (1)", color="#E45756")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Transaction count (log scale)")
    ax1.set_title("Class counts by temporal split")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{int(h):,}", (bar.get_x() + bar.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.5, xytext=(0, 3), textcoords="offset points")

    colors = ["#4C78A8", "#F58518", "#E45756"]
    b3 = ax2.bar(x, sub["fraud_rate_pct"], width=0.52, color=colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Fraud rate (%)")
    ax2.set_title("Fraud rate & Imbalance Ratio (IR) shift")
    ax2.set_ylim(0, max(sub["fraud_rate_pct"]) * 1.28)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, ir_label, pct in zip(b3, sub["ir_label"], sub["fraud_rate_pct"]):
        ax2.annotate(f"{pct:.4f}%\n({ir_label})", (bar.get_x() + bar.get_width() / 2, pct),
                     ha="center", va="bottom", fontsize=8.5, xytext=(0, 4), textcoords="offset points")

    fig.suptitle("Sparkov Class Distribution and Temporal Fraud-Rate Shift", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_accuracy_and_precision_trap(dist_df: pd.DataFrame, out_path: Path) -> None:
    sub = dist_df[dist_df["split"].isin(["train", "validation", "test"])].copy()
    labels = ["Train", "Validation", "Test"]
    x = np.arange(len(labels))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    acc_vals = sub["dummy_all_zero_accuracy_pct"].to_numpy()
    rec_vals = sub["dummy_all_zero_recall"].to_numpy()
    ba = ax1.bar(x - w / 2, acc_vals, w, label="Accuracy (all-zero)", color="#54A24B")
    br = ax1.bar(x + w / 2, rec_vals, w, label="Recall (all-zero)", color="#E45756")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Accuracy Paradox (dummy all-zero model)")
    ax1.legend(loc="center right")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in ba:
        h = bar.get_height()
        ax1.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h),
                     ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")
    for bar in br:
        ax1.annotate("0.00%", (bar.get_x() + bar.get_width() / 2, 0),
                     ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")

    rate_grid = np.logspace(-3.5, -0.7, 200)  # 0.03% to ~20%
    recall = 0.95
    for fpr, color in ((0.005, "#4C78A8"), (0.01, "#F58518"), (0.02, "#E45756"), (0.05, "#72B7B2")):
        prec = (rate_grid * recall) / (rate_grid * recall + (1 - rate_grid) * fpr) * 100.0
        ax2.plot(rate_grid * 100.0, prec, label=f"FPR = {fpr*100:.1f}%", color=color, linewidth=1.9)

    for s_name, ls, col in (("test", "--", "#333333"), ("validation", ":", "#777777")):
        r_pct = float(sub.loc[sub["split"] == s_name, "fraud_rate_pct"].iloc[0])
        ax2.axvline(r_pct, color=col, linestyle=ls, linewidth=1.2)
        ax2.text(r_pct * (0.93 if s_name == "test" else 1.07), 86 if s_name == "test" else 76,
                 f"{s_name.title()}\n{r_pct:.2f}%", fontsize=7.5,
                 ha="right" if s_name == "test" else "left", color=col)

    ax2.set_xscale("log")
    ax2.set_xlabel("Fraud rate / Base rate (%, log scale)")
    ax2.set_ylabel("Precision (%)")
    ax2.set_title("Base-rate effect on Precision (Recall = 95%)")
    ax2.set_ylim(0, 102)
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)

    fig.suptitle("Why Accuracy and Naive Precision Mislead on Imbalanced Data", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_im02_methods_comparison(comp_df: pd.DataFrame, out_path: Path) -> None:
    order = ["E3", "E10", "E6", "E7", "E8", "E9"]
    sub = comp_df[(comp_df["source_group"] == "official_e1_e10") & (comp_df["eval_split"] == "validation")].copy()
    sub = sub.set_index("experiment_id").loc[order].reset_index()

    labels = [
        "E3 (M1)\nBase / None",
        "E10 (M3)\nBase / Over",
        "E6 (M2)\nBeh / None",
        "E7\nBeh / Under",
        "E8 (M4)\nBeh / Over",
        "E9\nBeh / CW",
    ]
    colors = ["#9ECAE9", "#F2CF5B", "#4C78A8", "#72B7B2", "#2CA02C", "#E45756"]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6))

    # (a) Validation AP
    b_ap = axes[0].bar(x, sub["pr_auc"], color=colors, width=0.65)
    axes[0].set_ylim(0.855, 0.910)
    axes[0].set_ylabel("Validation AP (PR-AUC)")
    axes[0].set_title("(a) Ranking quality (AP)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7.6)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b_ap:
        h = bar.get_height()
        axes[0].annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.8, xytext=(0, 3), textcoords="offset points")

    # (b) Training time (s)
    b_t = axes[1].bar(x, sub["train_seconds"], color=colors, width=0.65)
    axes[1].set_ylim(0, max(sub["train_seconds"]) * 1.22)
    axes[1].set_ylabel("Train time (seconds)")
    axes[1].set_title("(b) Training time")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.6)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b_t:
        h = bar.get_height()
        axes[1].annotate(f"{h:.2f}s", (bar.get_x() + bar.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.8, xytext=(0, 3), textcoords="offset points")

    # (c) Threshold at validation FPR <= 1%
    b_th = axes[2].bar(x, sub["threshold"], color=colors, width=0.65)
    axes[2].set_ylim(0, max(sub["threshold"]) * 1.18)
    axes[2].set_ylabel("Score threshold (val FPR <= 1%)")
    axes[2].set_title("(c) Operating threshold shift")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=7.6)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b_th:
        h = bar.get_height()
        axes[2].annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                         ha="center", va="bottom", fontsize=7.8, xytext=(0, 3), textcoords="offset points")

    fig.suptitle("IM-02 Comparison on Sparkov Validation (LightGBM, E3/E6/E7-E10)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dist_df = build_class_distribution_table()
    sens_df = build_metric_sensitivity_table(dist_df)
    val_labels = _read_validation_labels()
    comp_df = build_im02_method_comparison(val_labels)
    eff_df = build_behavioral_vs_baseline_effect()

    dist_df.to_csv(OUT_DIR / "class_distribution_summary.csv", index=False)
    sens_df.to_csv(OUT_DIR / "metric_sensitivity_illustration.csv", index=False)
    comp_df.to_csv(OUT_DIR / "im02_method_comparison.csv", index=False)
    eff_df.to_csv(OUT_DIR / "im02_behavioral_vs_baseline_effect.csv", index=False)

    plot_split_distribution(dist_df, OUT_DIR / "01_split_class_distribution_and_rate.png")
    plot_accuracy_and_precision_trap(dist_df, OUT_DIR / "02_accuracy_vs_recall_and_precision_trap.png")
    plot_im02_methods_comparison(comp_df, OUT_DIR / "03_im02_methods_comparison.png")

    print(f"ANALYSIS COMPLETE -> {OUT_DIR}")


if __name__ == "__main__":
    main()
