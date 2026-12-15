"""Leakage-free training module with imbalance handling strategies."""

import time

from sklearn.pipeline import Pipeline

from src.models.preprocessing import build_preprocessor
from src.models.train import DEFAULT_CONFIG as DEFAULT_MODEL_CONFIG
from src.models.train import MODEL_CLASSES, load_model_config

from .strategies import (
    DEFAULT_IMBALANCE_CONFIG,
    apply_oversampling,
    apply_undersampling,
    get_class_weight_params,
    load_imbalance_config,
    summarize_class_distribution,
)


def train_with_imbalance(config, X_train, y_train, preprocessor=None):
    """Fit preprocessing, apply imbalance strategy on train only, and train classifier."""
    model_id = config["model_id"]
    if model_id not in MODEL_CLASSES:
        raise ValueError(f"Unknown model: {model_id}")

    strategy = config.get("strategy", "none") or "none"
    imb_cfg = load_imbalance_config(
        config.get("imbalance_config_path", DEFAULT_IMBALANCE_CONFIG)
    )
    seed = config.get("seed", imb_cfg.get("seed", 42))

    model_cfg = load_model_config(
        config.get("model_config_path")
        or config.get("config_path")
        or DEFAULT_MODEL_CONFIG
    )
    if model_id not in model_cfg["models"]:
        raise ValueError(f"Missing model config: {model_id}")

    params = dict(model_cfg["models"][model_id])
    params["random_state"] = seed

    if preprocessor is None:
        prep = build_preprocessor(
            numeric_features=config.get("numeric_features"),
            categorical_features=config.get("categorical_features"),
        )
    else:
        prep = preprocessor
    strategies_cfg = imb_cfg.get("strategies", {})

    started = time.perf_counter()

    X_train_t = prep.fit_transform(X_train, y_train)

    if strategy == "none":
        X_fit, y_fit = X_train_t, y_train
    elif strategy == "undersampling":
        ratio = config.get(
            "sampling_strategy",
            strategies_cfg.get("undersampling", {}).get("sampling_strategy", 0.1),
        )
        X_fit, y_fit = apply_undersampling(
            X_train_t, y_train, sampling_strategy=ratio, seed=seed
        )
    elif strategy == "oversampling":
        ratio = config.get(
            "sampling_strategy",
            strategies_cfg.get("oversampling", {}).get("sampling_strategy", 0.1),
        )
        X_fit, y_fit = apply_oversampling(
            X_train_t, y_train, sampling_strategy=ratio, seed=seed
        )
    elif strategy == "class_weight":
        X_fit, y_fit = X_train_t, y_train
        if model_id == "lgbm":
            # Remove conflicting class-weighting keys before setting scale_pos_weight.
            params.pop("class_weight", None)
            params.pop("is_unbalance", None)
        params.update(
            get_class_weight_params(
                model_id, y_train, strategies_cfg.get("class_weight")
            )
        )
    else:
        raise ValueError(f"Unknown imbalance strategy: {strategy}")

    classifier = MODEL_CLASSES[model_id](**params)
    classifier.fit(X_fit, y_fit)

    elapsed = time.perf_counter() - started
    sample_stats = summarize_class_distribution(y_train, y_fit)

    pipeline = Pipeline([
        ("preprocessor", prep),
        ("classifier", classifier),
    ])

    return pipeline, elapsed, sample_stats
