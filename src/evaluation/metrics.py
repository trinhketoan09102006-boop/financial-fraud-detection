"""Evaluation metrics for fraud detection.

Conventions (shared by the whole team):
- Positive class is fraud: ``is_fraud == 1``.
- ``score`` is the predicted fraud probability in [0, 1].
- A transaction is alerted when ``score >= threshold``.
- Threshold-free primary metric: PR-AUC computed as Average Precision (AP).
- Threshold metrics: precision, recall, F1, FPR.
- Predictions are joined to labels on ``trans_num``, never on index.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


PREDICTION_COLUMNS = ["trans_num", "model_id", "score", "split"]


def validate_inputs(y_true, scores):
    """Return clean numpy arrays or raise a clear error."""
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)

    if y.ndim != 1 or s.ndim != 1:
        raise ValueError("y_true and scores must be one-dimensional.")
    if len(y) != len(s):
        raise ValueError(f"Length mismatch: {len(y)} labels vs {len(s)} scores.")
    if len(y) == 0:
        raise ValueError("Empty evaluation set.")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("Labels must be 0/1.")
    if not np.isfinite(s).all():
        raise ValueError("Scores contain NaN or infinite values.")
    if ((s < 0) | (s > 1)).any():
        raise ValueError("Scores must be between 0 and 1.")

    return y.astype(int), s


def confusion_counts(y_true, scores, threshold):
    """Count TP, FP, TN, FN with the rule ``score >= threshold``."""
    y, s = validate_inputs(y_true, scores)
    pred = s >= threshold

    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))

    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _safe_div(numerator, denominator):
    """Return 0.0 instead of failing on division by zero."""
    return float(numerator / denominator) if denominator else 0.0


def threshold_metrics(y_true, scores, threshold):
    """Precision, recall, F1, FPR and alert rate at one threshold."""
    c = confusion_counts(y_true, scores, threshold)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    fpr = _safe_div(fp, fp + tn)
    alert_rate = _safe_div(tp + fp, tp + fp + tn + fn)

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "alert_rate": alert_rate,
        **c,
    }


def pr_auc(y_true, scores):
    """PR-AUC as Average Precision (no trapezoidal interpolation)."""
    y, s = validate_inputs(y_true, scores)
    if y.sum() == 0:
        raise ValueError("PR-AUC is undefined: no fraud cases in y_true.")
    return float(average_precision_score(y, s))


def roc_auc(y_true, scores):
    """ROC-AUC, reported for reference only (not used for selection)."""
    y, s = validate_inputs(y_true, scores)
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("ROC-AUC is undefined: only one class in y_true.")
    return float(roc_auc_score(y, s))


def evaluate(y_true, scores, threshold=None):
    """Full metric row: threshold-free metrics, plus threshold metrics if given."""
    y, s = validate_inputs(y_true, scores)

    row = {
        "n": int(len(y)),
        "n_fraud": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "pr_auc": pr_auc(y, s),
        "roc_auc": roc_auc(y, s),
    }

    if threshold is not None:
        row.update(threshold_metrics(y, s, threshold))

    return row


def attach_labels(predictions, labels):
    """Join a prediction frame to labels on ``trans_num`` (one-to-one).

    ``predictions`` follows the team contract: trans_num, model_id, score, split.
    ``labels`` must contain trans_num and is_fraud (e.g. a split parquet).
    Every prediction must find exactly one label.
    """
    missing = set(PREDICTION_COLUMNS) - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions missing columns: {sorted(missing)}")
    if not {"trans_num", "is_fraud"} <= set(labels.columns):
        raise ValueError("Labels need trans_num and is_fraud.")

    preds = predictions.copy()
    labs = labels[["trans_num", "is_fraud"]].copy()
    preds["trans_num"] = preds["trans_num"].astype("string")
    labs["trans_num"] = labs["trans_num"].astype("string")

    if preds["trans_num"].isna().any() or preds["trans_num"].duplicated().any():
        raise ValueError("Predictions have missing or duplicate trans_num.")
    if labs["trans_num"].duplicated().any():
        raise ValueError("Labels have duplicate trans_num.")

    merged = preds.merge(labs, on="trans_num", how="left", validate="one_to_one")

    unmatched = int(merged["is_fraud"].isna().sum())
    if unmatched:
        raise ValueError(f"{unmatched} predictions have no matching label.")

    merged["is_fraud"] = merged["is_fraud"].astype(int)
    return merged


def evaluate_prediction_frame(predictions, labels, threshold=None):
    """Evaluate one model's prediction CSV against labels."""
    merged = attach_labels(predictions, labels)

    model_ids = merged["model_id"].unique()
    splits = merged["split"].unique()
    if len(model_ids) != 1 or len(splits) != 1:
        raise ValueError("Evaluate one model_id and one split at a time.")

    row = {"model_id": model_ids[0], "split": splits[0]}
    row.update(evaluate(merged["is_fraud"], merged["score"], threshold))
    return row