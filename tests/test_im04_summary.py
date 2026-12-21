"""Unit tests for IM-04 synthesis script (synthetic data & read-only checks)."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.imbalance.summarize_im04 import (
    build_feature_gain_shift,
    build_unified_validation_comparison,
    run_im04_summary,
    theoretical_log_odds_shift,
)


def test_theoretical_log_odds_shift():
    p0 = 0.01
    # At spw = 1, probability is unchanged.
    assert math.isclose(theoretical_log_odds_shift(p0, 1.0), p0, rel_tol=1e-12)
    # At spw = (1 - p0) / p0, logit becomes 0 -> probability = 0.5.
    assert math.isclose(theoretical_log_odds_shift(p0, (1.0 - p0) / p0), 0.5, rel_tol=1e-12)
    # Monotonically increasing with spw.
    vals = theoretical_log_odds_shift(p0, np.array([1.0, 10.0, 50.0, 100.0]))
    assert np.all(np.diff(vals) > 0)


def test_build_unified_validation_comparison_deltas():
    cw_df = pd.DataFrame(
        [
            {
                "experiment_id": eid,
                "scale_pos_weight_setting": str(spw),
                "scale_pos_weight_actual": spw,
                "train_rows": 1000,
                "train_pos": 10,
                "train_neg": 990,
                "prep_seconds": 1.0,
                "fit_seconds": 2.0,
                "total_train_seconds": 3.0,
                "train_ap": 0.9,
                "validation_ap": ap,
                "selected_threshold": 0.1,
                "recall": 0.9,
                "precision": 0.4,
                "f1": 0.55,
                "fpr": 0.01,
                "alert_rate": 0.02,
                "fp_per_10k": 99.0,
            }
            for eid, spw, ap in (
                ("CW0", 1.0, 0.80),
                ("CW1", 10.0, 0.84),
                ("CW2", 50.0, 0.78),
                ("CW3", 100.0, 0.79),
                ("CW4", 99.0, 0.77),
            )
        ]
    )
    im02_df = pd.DataFrame(
        [
            {
                "experiment_id": eid,
                "source_group": "official_e1_e10",
                "eval_split": "validation",
                "strategy": strat,
                "before_neg": 990,
                "before_pos": 10,
                "after_total": after_t,
                "after_pos": after_p,
                "after_neg": after_n,
                "train_seconds": 2.5,
                "pr_auc": ap,
                "threshold": 0.2,
                "recall": 0.9,
                "precision": 0.4,
                "f1": 0.55,
                "fpr": 0.01,
                "alert_rate": 0.02,
            }
            for eid, strat, after_t, after_p, after_n, ap in (
                ("E3", "none", 1000, 10, 990, 0.75),
                ("E10", "oversampling", 1089, 99, 990, 0.74),
                ("E7", "undersampling", 110, 10, 100, 0.82),
                ("E8", "oversampling", 1089, 99, 990, 0.86),
            )
        ]
    )
    out = build_unified_validation_comparison(cw_df, im02_df)
    assert set(out["comparison_group"]) == {"behavioral_v1_primary", "baseline_v1_reference"}
    cw1_row = out[out["experiment_id"] == "CW1"].iloc[0]
    assert math.isclose(cw1_row["delta_ap_vs_ref"], 0.04, rel_tol=1e-12)
    assert math.isclose(cw1_row["rel_ap_vs_ref_pct"], 5.0, rel_tol=1e-12)
    e10_row = out[out["experiment_id"] == "E10"].iloc[0]
    assert math.isclose(e10_row["delta_ap_vs_ref"], -0.01, rel_tol=1e-12)


def test_build_feature_gain_shift_sums_to_100():
    cw_grp = pd.DataFrame(
        [
            {"experiment_id": "CW0", "scale_pos_weight_actual": 1.0, "feature_group": g, "gain": 25.0, "gain_share": 0.25, "split": 350.0, "split_share": 0.25}
            for g in ("amt", "behavioral_10", "categorical", "base_numeric_other")
        ]
    )
    fi = pd.DataFrame(
        [
            {"config": cfg, "feature": f, "gain": 10.0, "gain_share": 0.25, "split": 10.0}
            for cfg in ("M2", "M4")
            for f in ("amt", "amt_ratio", "category", "hour")
        ]
    )
    out = build_feature_gain_shift(cw_grp, fi)
    for cfg in ("CW0", "M2", "M4"):
        s = out[out["config_id"] == cfg]["gain_share_pct"].sum()
        assert math.isclose(s, 100.0, rel_tol=1e-12)


def test_run_im04_summary_manifest_and_refuse_overwrite(tmp_path: Path):
    out_dir = tmp_path / "im04_out"
    paths = run_im04_summary(out_dir, force=False)
    for p in paths.values():
        assert p.is_file() and p.stat().st_size > 0

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["task"] == "IM-04"
    assert manifest["raw_test_parquet_touched"] is False
    assert manifest["locked_test_used_for_selection"] is False
    assert len(manifest["files"]) == 8

    with pytest.raises(FileExistsError):
        run_im04_summary(out_dir, force=False)
