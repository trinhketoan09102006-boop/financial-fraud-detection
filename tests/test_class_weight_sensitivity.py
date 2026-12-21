"""Unit tests for IM-03 class weight sensitivity runner (synthetic data only)."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.imbalance.run_class_weight_sensitivity import (
    DEFAULT_CONFIG_PATH,
    ROOT,
    load_sensitivity_config,
    resolve_scale_pos_weight,
    run_sensitivity_experiment,
)


def _make_synthetic_dataset(n_train: int = 300, n_val: int = 120, seed: int = 7):
    rng = np.random.default_rng(seed)
    base_num = ["amt", "hour", "day_of_week", "month", "is_weekend", "age_at_transaction", "merchant_distance_km"]
    beh_num = [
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
    ]
    cat = ["merchant", "category"]

    def _frame(n: int, prefix: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        y = np.zeros(n, dtype=int)
        n_pos = max(12, n // 15)
        y[:n_pos] = 1
        rng.shuffle(y)

        data = {c: rng.normal(0, 1, n) for c in base_num + beh_num}
        data["amt"] = rng.lognormal(3.5, 0.7, n) + y * 200.0
        data["amt_ratio"] = np.abs(rng.normal(1.0, 0.5, n)) + y * 3.0
        data["merchant"] = rng.choice(["m_a", "m_b", "m_c"], size=n)
        data["category"] = rng.choice(["c_1", "c_2"], size=n)
        ids = pd.Series([f"{prefix}_{i}" for i in range(n)], dtype="string")
        return pd.DataFrame(data), pd.Series(y, dtype=int), ids

    X_tr, y_tr, _ = _frame(n_train, "tr")
    X_va, y_va, val_ids = _frame(n_val, "va")
    return X_tr, y_tr, X_va, y_va, val_ids, base_num + beh_num, beh_num, cat


def test_default_config_valid_and_clean():
    cfg = load_sensitivity_config(DEFAULT_CONFIG_PATH)
    exp_ids = [e["experiment_id"] for e in cfg["experiments"]]
    assert exp_ids == ["CW0", "CW1", "CW2", "CW3", "CW4"]
    assert cfg["experiments"][-1]["scale_pos_weight"] == "auto"

    y_sample = np.array([0] * 100 + [1] * 5)
    assert math.isclose(resolve_scale_pos_weight("auto", y_sample), 20.0, rel_tol=1e-12)
    assert math.isclose(resolve_scale_pos_weight(10.0, y_sample), 10.0, rel_tol=1e-12)


def test_config_rejects_forbidden_keys(tmp_path: Path):
    bad = {
        "model_id": "lgbm",
        "feature_set": "behavioral_v1",
        "experiments": [{"experiment_id": "CW0", "scale_pos_weight": 1.0, "is_unbalance": True}],
    }
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="Forbidden keys"):
        load_sensitivity_config(bad_path)


def test_smoke_run_and_nonempty_dir_refused(tmp_path: Path):
    cfg = load_sensitivity_config(DEFAULT_CONFIG_PATH)
    X_tr, y_tr, X_va, y_va, val_ids, num_cols, beh_cols, cat_cols = _make_synthetic_dataset()
    out_dir = tmp_path / "cw_out"

    results = run_sensitivity_experiment(
        cfg=cfg,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        val_ids=val_ids,
        numeric_features=num_cols,
        categorical_features=cat_cols,
        behavioral_features=beh_cols,
        output_dir=out_dir,
        split_hash="test_hash",
        commit_hash="test_commit",
        config_sha256="test_sha",
        model_config_path=ROOT / "configs" / "models" / "behavioral.yaml",
        eval_config_path=ROOT / "configs" / "evaluation.yaml",
        save_predictions=False,
        force=False,
    )

    main_df = results["main"]
    assert list(main_df["experiment_id"]) == ["CW0", "CW1", "CW2", "CW3", "CW4"]
    for col in ("train_ap", "validation_ap", "recall", "precision", "f1", "fpr", "alert_rate", "score_mean"):
        assert np.isfinite(main_df[col]).all()
        assert ((main_df[col] >= 0.0) & (main_df[col] <= 1.0)).all()

    # Mean predicted probability should move upward when positive weight increases sharply.
    assert main_df["score_mean"].iloc[-1] > main_df["score_mean"].iloc[0]

    op_df = results["operating_points"]
    assert set(op_df["operating_point"]) >= {"fpr_le_0.5pct", "fpr_le_1.0pct", "fpr_le_2.0pct", "fixed_0.50"}
    assert (out_dir / "class_weight_sensitivity.csv").is_file()
    assert (out_dir / "class_weight_feature_importance.csv").is_file()
    assert (out_dir / "class_weight_feature_group_summary.csv").is_file()

    with pytest.raises(FileExistsError):
        run_sensitivity_experiment(
            cfg=cfg,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            val_ids=val_ids,
            numeric_features=num_cols,
            categorical_features=cat_cols,
            behavioral_features=beh_cols,
            output_dir=out_dir,
            split_hash="test_hash",
            commit_hash="test_commit",
            config_sha256="test_sha",
            model_config_path=ROOT / "configs" / "models" / "behavioral.yaml",
            eval_config_path=ROOT / "configs" / "evaluation.yaml",
            save_predictions=False,
            force=False,
        )
