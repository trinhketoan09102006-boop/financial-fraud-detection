"""Read-only IM-04 synthesis script and handoff generator for Khoa (EV-03).

Reads existing IM-01, IM-02, IM-03, and locked ablation CSV/JSON outputs.
Never trains models, never touches raw/parquet test data, and refuses to
overwrite a non-empty output directory unless --force is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = ROOT / "results" / "imbalance" / "im04_summary"

BASE_NUMERIC_OTHER = {
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "age_at_transaction",
    "merchant_distance_km",
}
CATEGORICAL_FEATURES = {"merchant", "category"}
BEHAVIORAL_10 = {
    "txn_count_1h",
    "txn_count_24h",
    "txn_count_7d",
    "hist_amt_mean",
    "hist_amt_std",
    "amt_ratio",
    "txn_recency",
    "is_new_merchant",
    "is_new_category",
    "hour_deviation",
}

EXPECTED_SPLIT_HASH = (
    "aabb7d14153b48bc353dc84d25b624cce"
    "1b74f321edb74edfc6138ba08faf5b8"
)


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


def theoretical_log_odds_shift(p0: float, spw: np.ndarray | float) -> np.ndarray | float:
    """Apply pure prior/weight shift: sigmoid(logit(p0) + ln(spw))."""
    p = np.asarray(p0, dtype=float)
    w = np.asarray(spw, dtype=float)
    if np.any((p <= 0) | (p >= 1)) or np.any(w <= 0):
        raise ValueError("p0 must be in (0, 1) and spw must be > 0.")
    out = (w * p) / (1.0 - p + w * p)
    return float(out) if np.ndim(spw) == 0 else out


def _ensure_output_dir(output_dir: Path, force: bool) -> None:
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {output_dir}")
        if any(output_dir.iterdir()) and not force:
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}. Use --force to overwrite."
            )
    output_dir.mkdir(parents=True, exist_ok=True)


def build_unified_validation_comparison(
    cw_df: pd.DataFrame,
    im02_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine behavioral_v1 (CW0-CW4, E7, E8) and separate baseline_v1 refs (E3, E10)."""
    cw_map = {r["experiment_id"]: r for _, r in cw_df.iterrows()}
    val_off = im02_df[(im02_df["source_group"] == "official_e1_e10") & (im02_df["eval_split"] == "validation")]
    e_map = {r["experiment_id"]: r for _, r in val_off.iterrows()}

    e6_ap = float(cw_map["CW0"]["validation_ap"])
    e3_ap = float(e_map["E3"]["pr_auc"])
    rows = []

    # Primary comparable group: behavioral_v1 (19 features)
    for exp_id, label, method_group, spw_eff, ref_ap in (
        ("CW0", "CW0 / E6 (M2)\nNone (spw=1)", "unweighted_ref", 1.0, e6_ap),
        ("CW1", "CW1\nspw=10", "class_weight_sweep", 10.0, e6_ap),
        ("CW2", "CW2\nspw=50", "class_weight_sweep", 50.0, e6_ap),
        ("CW3", "CW3\nspw=100", "class_weight_sweep", 100.0, e6_ap),
        ("CW4", "CW4 / E9\nspw=172.82 (auto)", "class_weight_sweep", float(cw_map["CW4"]["scale_pos_weight_actual"]), e6_ap),
    ):
        r = cw_map[exp_id]
        val_ap = float(r["validation_ap"])
        delta = val_ap - ref_ap
        rows.append(
            {
                "comparison_group": "behavioral_v1_primary",
                "experiment_id": exp_id,
                "display_label": label,
                "method_group": method_group,
                "feature_set": "behavioral_v1",
                "strategy": "none" if exp_id == "CW0" else f"scale_pos_weight={r['scale_pos_weight_setting']}",
                "effective_pos_weight": spw_eff,
                "train_rows_used": int(r["train_rows"]),
                "train_pos_used": int(r["train_pos"]),
                "train_neg_used": int(r["train_neg"]),
                "train_seconds_comparable": float(r["total_train_seconds"]),
                "prep_seconds": float(r["prep_seconds"]),
                "fit_only_seconds": float(r["fit_seconds"]),
                "timing_note": "prep_seconds (4.64s shared once) + fit_seconds",
                "train_ap": float(r["train_ap"]),
                "validation_ap": val_ap,
                "ref_experiment": "CW0/E6",
                "delta_ap_vs_ref": delta,
                "rel_ap_vs_ref_pct": (delta / ref_ap * 100.0) if ref_ap else 0.0,
                "threshold_val_fpr_1pct": float(r["selected_threshold"]),
                "recall": float(r["recall"]),
                "precision": float(r["precision"]),
                "f1": float(r["f1"]),
                "fpr": float(r["fpr"]),
                "alert_rate": float(r["alert_rate"]),
                "fp_per_10k": float(r["fp_per_10k"]),
                "source_file": "results/imbalance/class_weight_sensitivity/sparkov/class_weight_sensitivity.csv",
            }
        )

    for exp_id, label in (
        ("E7", "E7\nUnder (0.1)"),
        ("E8", "E8 (M4)\nOver (0.1)"),
    ):
        r = e_map[exp_id]
        val_ap = float(r["pr_auc"])
        delta = val_ap - e6_ap
        eff_w = float((r["before_neg"] / r["before_pos"]) * 0.1)
        rows.append(
            {
                "comparison_group": "behavioral_v1_primary",
                "experiment_id": exp_id,
                "display_label": label,
                "method_group": "resampling",
                "feature_set": "behavioral_v1",
                "strategy": f"{r['strategy']}(0.1)",
                "effective_pos_weight": eff_w,
                "train_rows_used": int(r["after_total"]),
                "train_pos_used": int(r["after_pos"]),
                "train_neg_used": int(r["after_neg"]),
                "train_seconds_comparable": float(r["train_seconds"]),
                "prep_seconds": np.nan,
                "fit_only_seconds": np.nan,
                "timing_note": "prep + resample + fit (trainer.py)",
                "train_ap": np.nan,
                "validation_ap": val_ap,
                "ref_experiment": "CW0/E6",
                "delta_ap_vs_ref": delta,
                "rel_ap_vs_ref_pct": (delta / e6_ap * 100.0) if e6_ap else 0.0,
                "threshold_val_fpr_1pct": float(r["threshold"]),
                "recall": float(r["recall"]),
                "precision": float(r["precision"]),
                "f1": float(r["f1"]),
                "fpr": float(r["fpr"]),
                "alert_rate": float(r["alert_rate"]),
                "fp_per_10k": float(r["fpr"] * (1.0 - 1538.0 / 259335.0) * 10000.0),
                "source_file": "results/imbalance/analysis/im02_method_comparison.csv",
            }
        )

    # Separate baseline_v1 reference group (9 features)
    for exp_id, label in (
        ("E3", "E3 (M1)\nBase / None"),
        ("E10", "E10 (M3)\nBase / Over (0.1)"),
    ):
        r = e_map[exp_id]
        val_ap = float(r["pr_auc"])
        delta = val_ap - e3_ap
        eff_w = 1.0 if exp_id == "E3" else float((r["before_neg"] / r["before_pos"]) * 0.1)
        rows.append(
            {
                "comparison_group": "baseline_v1_reference",
                "experiment_id": exp_id,
                "display_label": label,
                "method_group": "baseline_ref",
                "feature_set": "baseline_v1",
                "strategy": "none" if exp_id == "E3" else "oversampling(0.1)",
                "effective_pos_weight": eff_w,
                "train_rows_used": int(r["after_total"]),
                "train_pos_used": int(r["after_pos"]),
                "train_neg_used": int(r["after_neg"]),
                "train_seconds_comparable": float(r["train_seconds"]),
                "prep_seconds": np.nan,
                "fit_only_seconds": np.nan,
                "timing_note": "prep + fit (ablation)" if exp_id == "E3" else "prep + resample + fit (trainer.py)",
                "train_ap": np.nan,
                "validation_ap": val_ap,
                "ref_experiment": "E3/M1",
                "delta_ap_vs_ref": delta,
                "rel_ap_vs_ref_pct": (delta / e3_ap * 100.0) if e3_ap else 0.0,
                "threshold_val_fpr_1pct": float(r["threshold"]),
                "recall": float(r["recall"]),
                "precision": float(r["precision"]),
                "f1": float(r["f1"]),
                "fpr": float(r["fpr"]),
                "alert_rate": float(r["alert_rate"]),
                "fp_per_10k": float(r["fpr"] * (1.0 - 1538.0 / 259335.0) * 10000.0),
                "source_file": "results/imbalance/analysis/im02_method_comparison.csv",
            }
        )

    return pd.DataFrame(rows)


def build_recall_fpr_tradeoff(cw_op_df: pd.DataFrame, im02_df: pd.DataFrame) -> pd.DataFrame:
    """Combine CW0-CW4 operating points with E7/E8 at FPR<=1% only (no extrapolation)."""
    rows = []
    for _, r in cw_op_df.iterrows():
        rows.append(
            {
                "experiment_id": r["experiment_id"],
                "method_type": "class_weight_sweep",
                "scale_pos_weight_actual": float(r["scale_pos_weight_actual"]),
                "operating_point": r["operating_point"],
                "threshold": float(r["threshold"]),
                "recall": float(r["recall"]),
                "precision": float(r["precision"]),
                "f1": float(r["f1"]),
                "fpr": float(r["fpr"]),
                "alert_rate": float(r["alert_rate"]),
                "fp_per_10k": float(r["fp_per_10k"]),
                "tp": int(r["tp"]),
                "fp": int(r["fp"]),
                "fn": int(r["fn"]),
                "tn": int(r["tn"]),
                "note": "Exact validation operating point (IM-03)",
            }
        )

    # E7 and E8: include FPR<=1.0% only; mark others N/A because no locked preds read in IM-04.
    val_off = im02_df[(im02_df["source_group"] == "official_e1_e10") & (im02_df["eval_split"] == "validation")]
    n_val = 259335
    n_pos = 1538
    n_neg = n_val - n_pos
    for exp_id in ("E7", "E8"):
        r = val_off[val_off["experiment_id"] == exp_id].iloc[0]
        tp = int(round(float(r["recall"]) * n_pos))
        fp = int(round(float(r["fpr"]) * n_neg))
        fn = n_pos - tp
        tn = n_neg - fp
        rows.append(
            {
                "experiment_id": exp_id,
                "method_type": "resampling",
                "scale_pos_weight_actual": float((r["before_neg"] / r["before_pos"]) * 0.1),
                "operating_point": "fpr_le_1.0pct",
                "threshold": float(r["threshold"]),
                "recall": float(r["recall"]),
                "precision": float(r["precision"]),
                "f1": float(r["f1"]),
                "fpr": float(r["fpr"]),
                "alert_rate": float(r["alert_rate"]),
                "fp_per_10k": float(fp / n_val * 10000.0),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "note": "From IM-02 validation summary (no extrapolation to 0.5%/2.0%/fixed_0.50)",
            }
        )
        for missing_op in ("fpr_le_0.5pct", "fpr_le_2.0pct", "fixed_0.50"):
            rows.append(
                {
                    "experiment_id": exp_id,
                    "method_type": "resampling",
                    "scale_pos_weight_actual": float((r["before_neg"] / r["before_pos"]) * 0.1),
                    "operating_point": missing_op,
                    "threshold": np.nan,
                    "recall": np.nan,
                    "precision": np.nan,
                    "f1": np.nan,
                    "fpr": np.nan,
                    "alert_rate": np.nan,
                    "fp_per_10k": np.nan,
                    "tp": np.nan,
                    "fp": np.nan,
                    "fn": np.nan,
                    "tn": np.nan,
                    "note": "N/A: not present in IM-02 locked summary; IM-04 is read-only",
                }
            )
    return pd.DataFrame(rows)


def build_locked_test_reference(
    abl_test_df: pd.DataFrame,
    rq_df: pd.DataFrame,
) -> pd.DataFrame:
    """Post-hoc locked test table for M1-M4 with bootstrap CI 95% (read-only)."""
    rq_pr = rq_df[rq_df["metric"] == "pr_auc"].set_index("compared")
    rows = []
    for _, r in abl_test_df.iterrows():
        cfg_id = str(r["config"])
        rq_row = rq_pr.loc[cfg_id] if cfg_id in rq_pr.index else None
        # For M4, attach RQ2b (M2 vs M4) and RQ3 (M1 vs M4) separately in text; use direct baseline here.
        if cfg_id == "M2":
            ci_low = float(rq_df[(rq_df["rq"] == "RQ1a") & (rq_df["metric"] == "pr_auc")]["ci_low"].iloc[0])
            ci_high = float(rq_df[(rq_df["rq"] == "RQ1a") & (rq_df["metric"] == "pr_auc")]["ci_high"].iloc[0])
            sig = bool(rq_df[(rq_df["rq"] == "RQ1a") & (rq_df["metric"] == "pr_auc")]["significant_95"].iloc[0])
            cmp_note = "RQ1a: M1 -> M2"
        elif cfg_id == "M3":
            ci_low = float(rq_df[(rq_df["rq"] == "RQ2a") & (rq_df["metric"] == "pr_auc")]["ci_low"].iloc[0])
            ci_high = float(rq_df[(rq_df["rq"] == "RQ2a") & (rq_df["metric"] == "pr_auc")]["ci_high"].iloc[0])
            sig = bool(rq_df[(rq_df["rq"] == "RQ2a") & (rq_df["metric"] == "pr_auc")]["significant_95"].iloc[0])
            cmp_note = "RQ2a: M1 -> M3"
        elif cfg_id == "M4":
            ci_low = float(rq_df[(rq_df["rq"] == "RQ2b") & (rq_df["metric"] == "pr_auc")]["ci_low"].iloc[0])
            ci_high = float(rq_df[(rq_df["rq"] == "RQ2b") & (rq_df["metric"] == "pr_auc")]["ci_high"].iloc[0])
            sig = bool(rq_df[(rq_df["rq"] == "RQ2b") & (rq_df["metric"] == "pr_auc")]["significant_95"].iloc[0])
            cmp_note = "RQ2b: M2 -> M4 (see rq_comparisons.csv for RQ1b/RQ3)"
        else:
            ci_low, ci_high, sig, cmp_note = np.nan, np.nan, False, "Baseline anchor"

        n_test = int(r["n"])
        rows.append(
            {
                "config": cfg_id,
                "experiment_id": r["experiment_id"],
                "feature_set": r["feature_set"],
                "strategy": r["strategy"],
                "role": "post_hoc_reference_only",
                "threshold_source": r["threshold_source"],
                "validation_pr_auc": float(r["validation_pr_auc"]),
                "test_pr_auc": float(r["pr_auc"]),
                "test_roc_auc_ref": float(r["roc_auc"]),
                "locked_threshold": float(r["threshold"]),
                "test_recall": float(r["recall"]),
                "test_precision": float(r["precision"]),
                "test_f1": float(r["f1"]),
                "test_fpr": float(r["fpr"]),
                "test_alert_rate": float(r["alert_rate"]),
                "test_fp_per_10k": float(r["fp"] / n_test * 10000.0),
                "test_tp": int(r["tp"]),
                "test_fp": int(r["fp"]),
                "test_fn": int(r["fn"]),
                "test_tn": int(r["tn"]),
                "bootstrap_comparison": cmp_note,
                "ap_diff_ci_low": ci_low,
                "ap_diff_ci_high": ci_high,
                "ap_diff_significant_95": sig if rq_row is not None else "",
            }
        )
    return pd.DataFrame(rows)


def build_feature_gain_shift(
    cw_grp_df: pd.DataFrame,
    ablation_fi_df: pd.DataFrame,
) -> pd.DataFrame:
    """Standardized 4-group gain share table for CW0-CW4 plus M2/M4 (identical definition)."""
    rows = []
    for _, r in cw_grp_df.iterrows():
        rows.append(
            {
                "source_group": "IM03_class_weight_sweep",
                "config_id": r["experiment_id"],
                "effective_pos_weight": float(r["scale_pos_weight_actual"]),
                "feature_group": r["feature_group"],
                "gain": float(r["gain"]),
                "gain_share": float(r["gain_share"]),
                "gain_share_pct": float(r["gain_share"] * 100.0),
                "split": float(r["split"]),
                "split_share": float(r["split_share"]),
                "split_share_pct": float(r["split_share"] * 100.0),
            }
        )

    def _grp(feat: str) -> str:
        if feat == "amt":
            return "amt"
        if feat in BEHAVIORAL_10:
            return "behavioral_10"
        if feat in CATEGORICAL_FEATURES:
            return "categorical"
        if feat in BASE_NUMERIC_OTHER:
            return "base_numeric_other"
        return "other"

    for cfg_id, eff_w in (("M2", 1.0), ("M4", (1031372.0 / 5968.0) * 0.1)):
        sub = ablation_fi_df[ablation_fi_df["config"] == cfg_id].copy()
        sub["feature_group"] = sub["feature"].map(_grp)
        grouped = sub.groupby("feature_group", as_index=False)[["gain", "gain_share", "split"]].sum()
        total_split = float(grouped["split"].sum())
        for _, r in grouped.iterrows():
            rows.append(
                {
                    "source_group": "ablation_locked",
                    "config_id": cfg_id,
                    "effective_pos_weight": float(eff_w),
                    "feature_group": r["feature_group"],
                    "gain": float(r["gain"]),
                    "gain_share": float(r["gain_share"]),
                    "gain_share_pct": float(r["gain_share"] * 100.0),
                    "split": float(r["split"]),
                    "split_share": float(r["split"] / total_split) if total_split else 0.0,
                    "split_share_pct": float(r["split"] / total_split * 100.0) if total_split else 0.0,
                }
            )
    return pd.DataFrame(rows)


def plot_01_class_weight_sensitivity(cw_df: pd.DataFrame, out_path: Path) -> None:
    spw = cw_df["scale_pos_weight_actual"].to_numpy(dtype=float)
    labels = ["1", "10", "50", "100", "172.8"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Left: Train AP vs Validation AP + gap annotation
    ax1.plot(spw, cw_df["train_ap"], marker="o", linewidth=2.0, color="#4C78A8", label="Train AP")
    ax1.plot(spw, cw_df["validation_ap"], marker="s", linewidth=2.2, color="#E45756", label="Validation AP")
    ax1.fill_between(spw, cw_df["validation_ap"], cw_df["train_ap"], color="#4C78A8", alpha=0.10, label="Gap (Train − Val)")
    ax1.set_xscale("log")
    ax1.set_xticks(spw)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.865, 0.942)
    ax1.set_xlabel("scale_pos_weight (log scale)")
    ax1.set_ylabel("Average Precision (PR-AUC)")
    ax1.set_title("(a) Train AP vs Validation AP & Gap")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.5)
    for x, tr, va, gap in zip(spw, cw_df["train_ap"], cw_df["validation_ap"], cw_df["ap_gap_train_minus_val"]):
        ax1.annotate(f"{va:.4f}", (x, va), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.6, color="#B22222")
        y_gap = tr + 0.0035 if gap < 0.012 else (tr + va) / 2.0
        ax1.annotate(f"Δ={gap:.3f}", (x, y_gap), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.0, color="#335577")

    # Right: Observed threshold (FPR<=1%) vs theoretical log-odds shift
    p0 = float(cw_df.iloc[0]["selected_threshold"])
    spw_curve = np.logspace(0, np.log10(max(spw)), 200)
    theo_curve = theoretical_log_odds_shift(p0, spw_curve)
    obs_thr = cw_df["selected_threshold"].to_numpy(dtype=float)

    ax2.plot(spw_curve, theo_curve, linestyle="--", linewidth=1.8, color="#54A24B", label="Theoretical pure shift\nsigmoid(logit(p₀) + ln(spw))")
    ax2.plot(spw, obs_thr, marker="o", linewidth=2.2, color="#F58518", label="Observed threshold\n(Val FPR ≤ 1.0%)")
    ax2.axhline(0.50, linestyle=":", color="#444444", linewidth=1.2, label="Fixed default t = 0.50")
    ax2.set_xscale("log")
    ax2.set_xticks(spw)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(-0.02, 0.90)
    ax2.set_xlabel("scale_pos_weight (log scale)")
    ax2.set_ylabel("Fraud probability threshold")
    ax2.set_title("(b) Operating Threshold Shift vs Theoretical Log-Odds")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.0)
    for x, y in zip(spw, obs_thr):
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.8, color="#B35900")

    fig.suptitle("IM-04: Class Weight Sensitivity on Sparkov Validation (LightGBM, behavioral_v1)", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.005, "Source: Sparkov Validation (259,335 rows, 1,538 fraud; seed=42; num_leaves=15, n_estimators=100).", ha="center", fontsize=8.0, color="#555555")
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_02_weight_vs_sampling(unified_df: pd.DataFrame, out_path: Path) -> None:
    prim = unified_df[unified_df["comparison_group"] == "behavioral_v1_primary"].copy()
    order = ["CW0", "CW1", "CW2", "CW3", "CW4", "E7", "E8"]
    prim = prim.set_index("experiment_id").loc[order].reset_index()

    labels = [
        "CW0/E6\nNone (1)",
        "CW1\nspw=10",
        "CW2\nspw=50",
        "CW3\nspw=100",
        "CW4/E9\nspw=172.8",
        "E7\nUnder 0.1",
        "E8 (M4)\nOver 0.1",
    ]
    colors = ["#4C78A8", "#72B7B2", "#E45756", "#D62728", "#A50F15", "#F58518", "#2CA02C"]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    b1 = ax1.bar(x, prim["validation_ap"], color=colors, width=0.66)
    e6_ap = float(prim.loc[prim["experiment_id"] == "CW0", "validation_ap"].iloc[0])
    ax1.axhline(e6_ap, linestyle="--", color="#333333", linewidth=1.1, label=f"Unweighted E6/CW0 ({e6_ap:.4f})")
    ax1.set_ylim(0.865, 0.910)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Validation AP (PR-AUC)")
    ax1.set_title("(a) Ranking quality (behavioral_v1, 19 features)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.0)
    for bar in b1:
        h = bar.get_height()
        ax1.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2, h),
                     textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.6)

    b2 = ax2.bar(x, prim["train_seconds_comparable"], color=colors, width=0.66)
    ax2.set_ylim(0, max(prim["train_seconds_comparable"]) * 1.24)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Recorded time (seconds, cross-session)*")
    ax2.set_title("(b) Reference train time (not same-session benchmark)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, rows_used in zip(b2, prim["train_rows_used"]):
        h = bar.get_height()
        ax2.annotate(f"{h:.2f}s\n({rows_used/1000:.0f}k)", (bar.get_x() + bar.get_width() / 2, h),
                     textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.1)

    fig.suptitle("Class Weight Sweep vs Resampling on behavioral_v1 (Sparkov Validation)", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.005, "*Order-of-magnitude only: CW0–CW4 = prep (4.64s once) + fit (IM-03 session); E7/E8 = trainer.py prep+resample+fit (earlier session; E7<4.64s shows session variance). Train AP missing for E7/E8.", ha="center", fontsize=7.3, color="#555555")
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_03_recall_fpr_tradeoff(cw_op_df: pd.DataFrame, out_path: Path) -> None:
    exp_ids = ["CW0", "CW1", "CW2", "CW3", "CW4"]
    x_labels = ["CW0\n(spw=1)", "CW1\n(spw=10)", "CW2\n(spw=50)", "CW3\n(spw=100)", "CW4\n(spw=172.8)"]
    x = np.arange(len(exp_ids))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Left: Recall under FPR caps 0.5%, 1.0%, 2.0%
    for op, label, color, marker in (
        ("fpr_le_0.5pct", "FPR ≤ 0.5%", "#4C78A8", "o"),
        ("fpr_le_1.0pct", "FPR ≤ 1.0%", "#F58518", "s"),
        ("fpr_le_2.0pct", "FPR ≤ 2.0%", "#2CA02C", "^"),
    ):
        sub = cw_op_df[cw_op_df["operating_point"] == op].set_index("experiment_id").loc[exp_ids]
        ax1.plot(x, sub["recall"] * 100.0, marker=marker, linewidth=2.0, color=color, label=label)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8.3)
    ax1.set_ylim(89.5, 98.5)
    ax1.set_ylabel("Recall (%)")
    ax1.set_title("(a) Recall under controlled FPR caps")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.5)

    # Right: Fixed threshold t = 0.50 -> FP explosion vs Precision drop
    f50 = cw_op_df[cw_op_df["operating_point"] == "fixed_0.50"].set_index("experiment_id").loc[exp_ids]
    bars = ax2.bar(x, f50["fp"], color="#E45756", width=0.55, alpha=0.88, label="False Positives (FP)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.3)
    ax2.set_ylabel("False Positives count (t = 0.50)", color="#B22222")
    ax2.tick_params(axis="y", labelcolor="#B22222")
    ax2.set_ylim(0, max(f50["fp"]) * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{int(h):,}", (bar.get_x() + bar.get_width() / 2, h),
                     textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.8, color="#8B0000")

    ax2b = ax2.twinx()
    ax2b.plot(x, f50["precision"] * 100.0, color="#4C78A8", marker="o", linewidth=2.2, label="Precision (%)")
    ax2b.set_ylabel("Precision (%) at t = 0.50", color="#2B5B84")
    ax2b.tick_params(axis="y", labelcolor="#2B5B84")
    ax2b.set_ylim(0, 105)
    ax2.set_title("(b) False positive explosion at fixed t = 0.50")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.0)

    fig.suptitle("Recall–FPR Trade-off and Fixed-Threshold Calibration Breakdown (Sparkov Validation)", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.005, "Source: results/imbalance/class_weight_sensitivity/sparkov/class_weight_operating_points.csv (259,335 rows, 1,538 fraud).", ha="center", fontsize=8.0, color="#555555")
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_04_feature_gain_shift(fg_df: pd.DataFrame, out_path: Path) -> None:
    order = ["CW0", "CW1", "CW2", "CW3", "CW4", "M2", "M4"]
    labels = [
        "CW0\n(spw=1)",
        "CW1\n(spw=10)",
        "CW2\n(spw=50)",
        "CW3\n(spw=100)",
        "CW4\n(spw=172.8)",
        "M2 (E6)\nNone",
        "M4 (E8)\nOver 0.1",
    ]
    groups = [
        ("amt", "amt", "#E45756"),
        ("behavioral_10", "behavioral_10", "#2CA02C"),
        ("categorical", "categorical (merchant/category)", "#4C78A8"),
        ("base_numeric_other", "other base numeric (6)", "#F58518"),
    ]
    pivot = fg_df.pivot(index="config_id", columns="feature_group", values="gain_share_pct").loc[order]
    x = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    bottom = np.zeros(len(order))
    for key, label, color in groups:
        vals = pivot[key].to_numpy(dtype=float)
        bars = ax.bar(x, vals, bottom=bottom, width=0.64, label=label, color=color)
        for bar, v, b in zip(bars, vals, bottom):
            if v >= 5.5:
                ax.text(bar.get_x() + bar.get_width() / 2, b + v / 2, f"{v:.1f}%",
                        ha="center", va="center", fontsize=7.8, color="white", fontweight="bold")
        bottom += vals

    ax.axvline(4.5, linestyle="--", color="#333333", linewidth=1.2)
    ax.text(2.0, 102.5, "IM-03 Class Weight Sweep", ha="center", fontsize=8.8, fontweight="bold")
    ax.text(5.5, 102.5, "Locked Ablation", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 109)
    ax.set_ylabel("Share of total split gain (%)")
    ax.set_title("LightGBM Feature Gain Share Shift: amt vs behavioral_10 (total splits = 1,400 each)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=8.4)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.text(0.5, 0.005, "Source: IM-03 class_weight_feature_group_summary.csv & ablation feature_importance.csv (verified identical definition: sum=100%, CW0 == M2).", ha="center", fontsize=7.8, color="#555555")
    fig.tight_layout(rect=[0, 0.04, 1, 0.98])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_im04_summary(output_dir: Path, force: bool = False) -> dict[str, Path]:
    _ensure_output_dir(output_dir, force=force)

    cw_df = pd.read_csv(ROOT / "results" / "imbalance" / "class_weight_sensitivity" / "sparkov" / "class_weight_sensitivity.csv")
    cw_op_df = pd.read_csv(ROOT / "results" / "imbalance" / "class_weight_sensitivity" / "sparkov" / "class_weight_operating_points.csv")
    cw_grp_df = pd.read_csv(ROOT / "results" / "imbalance" / "class_weight_sensitivity" / "sparkov" / "class_weight_feature_group_summary.csv")
    im02_df = pd.read_csv(ROOT / "results" / "imbalance" / "analysis" / "im02_method_comparison.csv")
    abl_test_df = pd.read_csv(ROOT / "results" / "evaluation" / "sparkov" / "ablation" / "test" / "ablation_test.csv")
    rq_df = pd.read_csv(ROOT / "results" / "evaluation" / "sparkov" / "ablation" / "test" / "rq_comparisons.csv")
    abl_fi_df = pd.read_csv(ROOT / "results" / "evaluation" / "sparkov" / "ablation" / "error_analysis" / "feature_importance.csv")

    unified_df = build_unified_validation_comparison(cw_df, im02_df)
    tradeoff_df = build_recall_fpr_tradeoff(cw_op_df, im02_df)
    test_ref_df = build_locked_test_reference(abl_test_df, rq_df)
    fg_df = build_feature_gain_shift(cw_grp_df, abl_fi_df)

    paths = {
        "unified_csv": output_dir / "im04_unified_validation_comparison.csv",
        "tradeoff_csv": output_dir / "im04_recall_fpr_tradeoff.csv",
        "test_ref_csv": output_dir / "im04_locked_test_reference.csv",
        "feature_gain_csv": output_dir / "im04_feature_gain_shift.csv",
        "fig_01": output_dir / "01_class_weight_sensitivity.png",
        "fig_02": output_dir / "02_weight_vs_sampling_comparison.png",
        "fig_03": output_dir / "03_recall_fpr_tradeoff.png",
        "fig_04": output_dir / "04_feature_gain_shift.png",
        "manifest": output_dir / "handoff_manifest_khoa.json",
    }

    unified_df.to_csv(paths["unified_csv"], index=False)
    tradeoff_df.to_csv(paths["tradeoff_csv"], index=False)
    test_ref_df.to_csv(paths["test_ref_csv"], index=False)
    fg_df.to_csv(paths["feature_gain_csv"], index=False)

    plot_01_class_weight_sensitivity(cw_df, paths["fig_01"])
    plot_02_weight_vs_sampling(unified_df, paths["fig_02"])
    plot_03_recall_fpr_tradeoff(cw_op_df, paths["fig_03"])
    plot_04_feature_gain_shift(fg_df, paths["fig_04"])

    commit_hash, git_status = git_info()
    file_checksums = {
        p.name: {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}
        for k, p in paths.items()
        if k != "manifest"
    }
    manifest = {
        "task": "IM-04",
        "handoff_to": "Khoa (EV-03)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "sparkov",
        "seed": 42,
        "split_hash": EXPECTED_SPLIT_HASH,
        "commit_hash": commit_hash,
        "git_status_summary": git_status,
        "raw_test_parquet_touched": False,
        "locked_test_used_for_selection": False,
        "locked_test_role": "post_hoc_reference_only",
        "timing_compatibility_note": "Order-of-magnitude reference only: IM-03 reports prep_seconds (4.64s shared once) + fit_seconds; E7/E8 report trainer.py total time (prep + resample + fit) from an earlier session (E7 4.62s < IM-03 prep 4.64s reflects cross-session measurement variance). Train AP is not stored in locked E7/E8 artifacts.",
        "feature_importance_compatibility_note": "Verified identical definition between IM-03 and ablation feature_importance.csv (sum gain_share=1.0, sum split=1400, CW0==M2 exactly).",
        "share_b_better_note": "In src/evaluation/stats.py (paired_bootstrap), lower FPR is better (d < 0); for AP, Recall, Precision higher is better (d > 0).",
        "provenance_commits": {
            "IM01_IM02": "1020d80f8e2152fc3c455c08f0177d90e9a4120c (committed at f8c88aa)",
            "IM03_IM04": "f8c88aaaf0c2402292c740d8496617fdeeb51302",
            "E1_E3_baseline_v1": "b05980ad42d2ff3c5f4726fd7f05a21a3123ce42",
            "E4_E6_behavioral_v1": "8028317f5b6eea78fc48198851df15c81e64d28e",
            "E7_E10_imbalance": "6d81bc73d90f629d42d94d7991b01e52c2907d58",
            "M1_M4_ablation_lock": "96097865d365a86d27b70d9ab022f470cab29a76",
        },
        "column_dictionary": {
            "im04_unified_validation_comparison.csv": "comparison_group separates behavioral_v1_primary (CW0-CW4, E7, E8) from baseline_v1_reference (E3, E10).",
            "im04_recall_fpr_tradeoff.csv": "Multi-threshold validation operating points for CW0-CW4; E7/E8 populated only at fpr_le_1.0pct (others marked N/A).",
            "im04_locked_test_reference.csv": "Post-hoc locked test metrics for M1-M4 with bootstrap 95% CI from rq_comparisons.csv.",
            "im04_feature_gain_shift.csv": "4-group split gain share (%) for CW0-CW4 and locked M2/M4.",
        },
        "files": file_checksums,
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IM-04 synthesis tables, charts, and handoff manifest.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--force", action="store_true", default=False)
    args = parser.parse_args()

    run_im04_summary(args.output_dir, force=args.force)
    print(f"IM-04 SUMMARY COMPLETED -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
