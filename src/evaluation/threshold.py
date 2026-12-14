"""Threshold selection on validation (owner: Khoa).

Rules:
- Thresholds are chosen on the validation split only.
- The chosen threshold is saved to JSON and locked before test evaluation.
- Alert rule is the same as in metrics.py: ``score >= threshold``.
"""

import json
from pathlib import Path

import numpy as np
import yaml

from .metrics import threshold_metrics, validate_inputs


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_CONFIG = ROOT / "configs" / "evaluation.yaml"


def load_evaluation_config(path=DEFAULT_EVAL_CONFIG):
    with Path(path).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict) or "threshold" not in config:
        raise ValueError("Invalid evaluation configuration.")
    return config


def threshold_curve(y_true, scores):
    """TP/FP counts for every distinct candidate threshold, highest first.

    Candidate thresholds are the distinct score values. At threshold t,
    every transaction with score >= t is alerted, so tied scores are
    always alerted together.
    """
    y, s = validate_inputs(y_true, scores)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Threshold selection needs both classes.")

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    tp_cum = np.cumsum(y_sorted)
    fp_cum = np.cumsum(1 - y_sorted)

    # Last position of each group of equal scores.
    last = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]

    tp = tp_cum[last]
    fp = fp_cum[last]
    precision = tp / (tp + fp)
    recall = tp / n_pos
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)

    return {
        "thresholds": s_sorted[last],
        "tp": tp,
        "fp": fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fp / n_neg,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def threshold_for_fpr(y_true, scores, target_fpr):
    """Lowest threshold whose FPR <= target_fpr (i.e. max recall under the FPR cap).

    If even the top score breaks the cap, return a threshold just above the
    max score, meaning "alert nothing".
    """
    if not 0 <= target_fpr <= 1:
        raise ValueError("target_fpr must be in [0, 1].")

    curve = threshold_curve(y_true, scores)
    ok = np.flatnonzero(curve["fpr"] <= target_fpr)

    if len(ok) == 0:
        return float(np.nextafter(curve["thresholds"][0], np.inf))

    # FPR grows as the threshold goes down, so the last index that still
    # satisfies the cap is the lowest valid threshold.
    return float(curve["thresholds"][ok[-1]])


def threshold_max_f1(y_true, scores):
    """Threshold with the highest F1; ties go to the higher threshold."""
    curve = threshold_curve(y_true, scores)
    best = int(np.argmax(curve["f1"]))  # first max = highest threshold
    return float(curve["thresholds"][best])


def recall_at_fpr(y_true, scores, target_fpr):
    """Recall (and the other metrics) at the threshold picked for target_fpr.

    Use on validation to choose the threshold. On test, apply the locked
    threshold with ``threshold_metrics`` instead of calling this again.
    """
    t = threshold_for_fpr(y_true, scores, target_fpr)
    row = threshold_metrics(y_true, scores, t)
    row["target_fpr"] = float(target_fpr)
    return row


def select_threshold(y_val, scores_val, method="target_fpr", target_fpr=0.01):
    """Pick a threshold on validation and return it with validation metrics."""
    if method == "target_fpr":
        t = threshold_for_fpr(y_val, scores_val, target_fpr)
    elif method == "max_f1":
        t = threshold_max_f1(y_val, scores_val)
    else:
        raise ValueError(f"Unknown threshold method: {method}")

    record = {"method": method, "selected_on": "validation"}
    if method == "target_fpr":
        record["target_fpr"] = float(target_fpr)
    record["validation_metrics"] = threshold_metrics(y_val, scores_val, t)
    record["threshold"] = float(t)
    return record


def save_threshold(path, record, **metadata):
    """Write the locked threshold with experiment metadata to JSON."""
    if record.get("selected_on") != "validation":
        raise ValueError("Only thresholds selected on validation can be locked.")

    payload = {**metadata, **record}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_threshold(path):
    """Read a locked threshold. Test evaluation must use this value as-is."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("selected_on") != "validation":
        raise ValueError("Locked threshold was not selected on validation.")
    return payload