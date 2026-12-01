"""Tests for src.evaluation.metrics."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.evaluation.metrics import (
    attach_labels,
    confusion_counts,
    evaluate,
    evaluate_prediction_frame,
    pr_auc,
    threshold_metrics,
)


# 10 transactions, 3 fraud. Hand-checked at threshold 0.5:
# alerted = scores >= 0.5 -> indexes 0, 1, 2, 5
# TP = 0, 1 (2)   FP = 2, 5 (2)   FN = 9 (1)   TN = 3, 4, 6, 7, 8 (5)
Y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
S = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.5, 0.3, 0.05, 0.4, 0.45])


def test_confusion_counts_by_hand():
    assert confusion_counts(Y, S, 0.5) == {"tp": 2, "fp": 2, "tn": 5, "fn": 1}


def test_confusion_counts_match_sklearn():
    tn, fp, fn, tp = confusion_matrix(Y, (S >= 0.5).astype(int)).ravel()
    assert confusion_counts(Y, S, 0.5) == {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def test_threshold_metrics_by_hand():
    m = threshold_metrics(Y, S, 0.5)
    assert m["precision"] == pytest.approx(2 / 4)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert m["fpr"] == pytest.approx(2 / 7)
    assert m["alert_rate"] == pytest.approx(4 / 10)


def test_threshold_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    s = np.clip(rng.random(2000) * 0.6 + y * 0.4, 0, 1)
    pred = (s >= 0.55).astype(int)

    m = threshold_metrics(y, s, 0.55)
    assert m["precision"] == pytest.approx(precision_score(y, pred))
    assert m["recall"] == pytest.approx(recall_score(y, pred))
    assert m["f1"] == pytest.approx(f1_score(y, pred))


def test_score_equal_to_threshold_is_alerted():
    c = confusion_counts([1, 0], [0.5, 0.5], 0.5)
    assert c["tp"] == 1 and c["fp"] == 1


def test_no_alerts_gives_zero_not_error():
    m = threshold_metrics(Y, S, 1.01)
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0
    assert m["fpr"] == 0.0


def test_pr_auc_matches_sklearn_average_precision():
    assert pr_auc(Y, S) == pytest.approx(average_precision_score(Y, S))


def test_pr_auc_random_scores_near_fraud_rate():
    rng = np.random.default_rng(1)
    y = (rng.random(200_000) < 0.005).astype(int)
    s = rng.random(200_000)
    assert pr_auc(y, s) == pytest.approx(y.mean(), abs=0.002)


def test_pr_auc_without_fraud_raises():
    with pytest.raises(ValueError, match="no fraud"):
        pr_auc([0, 0, 0], [0.1, 0.2, 0.3])


@pytest.mark.parametrize(
    "y, s",
    [
        ([0, 1], [0.1]),          # length mismatch
        ([0, 2], [0.1, 0.2]),     # bad label
        ([0, 1], [0.1, np.nan]),  # NaN score
        ([0, 1], [0.1, 1.2]),     # score > 1
    ],
)
def test_invalid_inputs_raise(y, s):
    with pytest.raises(ValueError):
        evaluate(y, s)


def test_evaluate_row_contains_all_metrics():
    row = evaluate(Y, S, threshold=0.5)
    for key in ["n", "n_fraud", "pr_auc", "roc_auc", "precision", "recall", "f1", "fpr"]:
        assert key in row
    assert row["n"] == 10 and row["n_fraud"] == 3


def _frames():
    ids = [f"t{i}" for i in range(len(Y))]
    preds = pd.DataFrame({
        "trans_num": ids,
        "model_id": "lgbm",
        "score": S,
        "split": "validation",
    })
    # Labels deliberately in a different row order: join must use trans_num.
    labels = pd.DataFrame({"trans_num": ids, "is_fraud": Y}).iloc[::-1]
    return preds, labels


def test_attach_labels_joins_on_trans_num_not_index():
    preds, labels = _frames()
    merged = attach_labels(preds, labels)
    assert merged["is_fraud"].tolist() == Y.tolist()


def test_attach_labels_rejects_unmatched_ids():
    preds, labels = _frames()
    with pytest.raises(ValueError, match="no matching label"):
        attach_labels(preds, labels.iloc[1:])


def test_attach_labels_rejects_duplicate_predictions():
    preds, labels = _frames()
    with pytest.raises(ValueError, match="duplicate"):
        attach_labels(pd.concat([preds, preds.iloc[:1]]), labels)


def test_evaluate_prediction_frame():
    preds, labels = _frames()
    row = evaluate_prediction_frame(preds, labels, threshold=0.5)
    assert row["model_id"] == "lgbm"
    assert row["split"] == "validation"
    assert row["pr_auc"] == pytest.approx(average_precision_score(Y, S))
    assert row["recall"] == pytest.approx(2 / 3)