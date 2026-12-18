"""Paired bootstrap for comparing two models on the same evaluation rows.

Uses the Poisson bootstrap: every row gets a Poisson(1) weight per resample,
which approximates resampling rows with replacement and lets each model's
scores be sorted once, so 500+ resamples over 555k test rows stay fast.
"""

import numpy as np


class _SortedScores:
    """Pre-sorted view of one model's scores for fast weighted AP."""

    def __init__(self, y, scores):
        self.order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
        s_sorted = np.asarray(scores, dtype=float)[self.order]
        self.y_sorted = np.asarray(y, dtype=float)[self.order]
        self.last = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]

    def average_precision(self, weights=None):
        """Average Precision, identical to sklearn's with sample weights."""
        w = np.ones_like(self.y_sorted) if weights is None else weights[self.order]
        tp = np.cumsum(w * self.y_sorted)[self.last]
        fp = np.cumsum(w * (1.0 - self.y_sorted))[self.last]
        if tp[-1] <= 0:
            return float("nan")
        precision = tp / np.maximum(tp + fp, 1e-300)
        recall = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _rates_at_threshold(y, alerted, w):
    pos = np.sum(w * y)
    neg = np.sum(w * (1 - y))
    tp = np.sum(w * y * alerted)
    fp = np.sum(w * (1 - y) * alerted)
    recall = tp / pos if pos > 0 else np.nan
    fpr = fp / neg if neg > 0 else np.nan
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return recall, fpr, precision


def paired_bootstrap(y, scores_a, scores_b, threshold_a, threshold_b, n_boot=500, seed=42):
    """Bootstrap the difference B − A for AP and for rates at locked thresholds.

    Returns a dict per metric: observed difference, 95% percentile CI, and the
    share of resamples where B is better than A.
    """
    y = np.asarray(y, dtype=float)
    a = _SortedScores(y, scores_a)
    b = _SortedScores(y, scores_b)
    alert_a = (np.asarray(scores_a) >= threshold_a).astype(float)
    alert_b = (np.asarray(scores_b) >= threshold_b).astype(float)
    ones = np.ones_like(y)

    def metrics(w):
        ra, fa, pa = _rates_at_threshold(y, alert_a, w)
        rb, fb, pb = _rates_at_threshold(y, alert_b, w)
        return {
            "pr_auc": b.average_precision(w) - a.average_precision(w),
            "recall": rb - ra,
            "fpr": fb - fa,
            "precision": pb - pa,
        }

    observed = metrics(ones)
    rng = np.random.default_rng(seed)
    draws = {k: np.empty(n_boot) for k in observed}
    for i in range(n_boot):
        w = rng.poisson(1.0, size=len(y)).astype(float)
        for k, v in metrics(w).items():
            draws[k][i] = v

    out = {}
    for k, v in observed.items():
        d = draws[k][np.isfinite(draws[k])]
        # For FPR, lower is better; "better" share is computed accordingly.
        better = np.mean(d < 0) if k == "fpr" else np.mean(d > 0)
        out[k] = {
            "diff": float(v),
            "ci_low": float(np.percentile(d, 2.5)),
            "ci_high": float(np.percentile(d, 97.5)),
            "share_b_better": float(better),
        }
    return out
