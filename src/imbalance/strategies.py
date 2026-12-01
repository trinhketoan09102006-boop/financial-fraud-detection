"""Imbalance handling adapters: undersampling, oversampling, and class weighting."""

from pathlib import Path

import numpy as np
import yaml
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMBALANCE_CONFIG = ROOT / "configs" / "imbalance" / "imbalance.yaml"


def load_imbalance_config(path=DEFAULT_IMBALANCE_CONFIG):
    """Load and validate imbalance YAML configuration."""
    with Path(path).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict) or "strategies" not in config:
        raise ValueError("Invalid imbalance configuration.")

    return config


def apply_undersampling(X_train, y_train, sampling_strategy=0.1, seed=42):
    """Downsample majority class on train only using RandomUnderSampler."""
    sampler = RandomUnderSampler(
        sampling_strategy=sampling_strategy,
        random_state=seed,
    )
    return sampler.fit_resample(X_train, y_train)


def apply_oversampling(X_train, y_train, sampling_strategy=0.1, seed=42):
    """Upsample minority class on train only using RandomOverSampler."""
    sampler = RandomOverSampler(
        sampling_strategy=sampling_strategy,
        random_state=seed,
    )
    return sampler.fit_resample(X_train, y_train)


def get_class_weight_params(model_id, y_train, strategy_cfg=None):
    """Return classifier class-weight parameters for lr, rf, or lgbm."""
    cfg = strategy_cfg or {}

    if model_id in ("lr", "rf"):
        model_cfg = cfg.get(model_id, {}) if isinstance(cfg, dict) else {}
        return {"class_weight": model_cfg.get("class_weight", "balanced")}

    if model_id == "lgbm":
        model_cfg = cfg.get("lgbm", {}) if isinstance(cfg, dict) else {}
        override = model_cfg.get("scale_pos_weight", "auto")
        if override is not None and override != "auto":
            return {"scale_pos_weight": float(override)}

        y_arr = np.asarray(y_train)
        n_pos = int((y_arr == 1).sum())
        n_neg = int((y_arr == 0).sum())
        if n_pos == 0:
            raise ValueError("Cannot compute scale_pos_weight with zero positive samples.")
        return {"scale_pos_weight": float(n_neg / n_pos)}

    raise ValueError(f"Unsupported model_id for class_weight: {model_id}")


def summarize_class_distribution(y_before, y_after):
    """Summarize class 0/1 counts and positive rates before and after resampling."""
    before = np.asarray(y_before)
    after = np.asarray(y_after)

    b_neg = int((before == 0).sum())
    b_pos = int((before == 1).sum())
    a_neg = int((after == 0).sum())
    a_pos = int((after == 1).sum())

    b_total = len(before)
    a_total = len(after)

    return {
        "before_total": b_total,
        "before_neg": b_neg,
        "before_pos": b_pos,
        "before_pos_rate": float(b_pos / b_total) if b_total else 0.0,
        "after_total": a_total,
        "after_neg": a_neg,
        "after_pos": a_pos,
        "after_pos_rate": float(a_pos / a_total) if a_total else 0.0,
    }
