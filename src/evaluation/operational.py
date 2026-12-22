"""Operational metrics for M1–M4 from existing predictions (owner: Khoa).

Answers "if analysts can review K alerts, how many frauds do they catch?":
    Precision@K, Recall@K for fixed K and for alert budgets (% of transactions),
    plus alert volume per day and false alerts per caught fraud at the locked threshold.

Uses the prediction files written by run_ablation (no retraining, no new selection):
    results/evaluation/<dataset>/ablation/predictions/M{1..4}_{validation,test}.csv

    python -m src.evaluation.operational              # sparkov, needs data/splits
    python -m src.evaluation.operational --dataset mock

Every input is checked before any metric is computed (K01): one prediction per
transaction, predictions cover exactly the labelled split, scores finite and in
[0, 1], the prediction file belongs to the requested split, and the split itself
is the one recorded in lock.json. Any violation raises ``InputValidationError``.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.split import stable_split_hash  # noqa: E402

from .plots import SERIES_COLORS, TEXT, TEXT_MUTED, _style  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ["M1", "M2", "M3", "M4"]
FIXED_K = [100, 500, 1000, 2000, 5000]
BUDGETS = [0.001, 0.005, 0.01]


class InputValidationError(ValueError):
    """Inputs to the operational metrics are inconsistent; nothing is computed."""


def _preview(values, n=5):
    values = list(values)
    more = f" (+{len(values) - n} more)" if len(values) > n else ""
    return ", ".join(map(str, values[:n])) + more


def check_arrays(y, scores):
    """Validate label and score arrays used by every metric in this module."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.ndim != 1 or len(y) != len(scores):
        raise InputValidationError(f"y and scores must be 1-D and equally long ({y.shape} vs {scores.shape})")
    if len(y) == 0:
        raise InputValidationError("no transactions to evaluate")
    if not np.isin(y, [0, 1]).all():
        raise InputValidationError("labels must be 0 or 1")
    if not np.isfinite(scores).all():
        raise InputValidationError(f"{int((~np.isfinite(scores)).sum())} scores are NaN or infinite")
    if (scores < 0).any() or (scores > 1).any():
        raise InputValidationError(
            f"{int(((scores < 0) | (scores > 1)).sum())} scores outside [0, 1] "
            f"(min {scores.min():.6g}, max {scores.max():.6g})")
    return y.astype(int), scores


def check_labels(labels, split):
    """The labelled split: unique, non-empty IDs, binary labels, valid timestamps."""
    if labels.empty:
        raise InputValidationError(f"{split}: no labelled transactions")
    ids = labels["trans_num"]
    if ids.isna().any() or (ids.astype(str).str.strip() == "").any():
        raise InputValidationError(f"{split}: labels contain empty trans_num")
    dup = ids[ids.duplicated()].unique()
    if len(dup):
        raise InputValidationError(f"{split}: {len(dup)} duplicated trans_num in labels: {_preview(dup)}")
    if not labels["is_fraud"].isin([0, 1]).all():
        raise InputValidationError(f"{split}: is_fraud must be 0 or 1")
    if labels["timestamp"].isna().any():
        raise InputValidationError(f"{split}: labels contain missing timestamps")


def check_predictions(pred, labels, split, source="predictions"):
    """One finite score in [0, 1] per labelled transaction of ``split``, nothing more, nothing less."""
    missing_cols = {"trans_num", "score"} - set(pred.columns)
    if missing_cols:
        raise InputValidationError(f"{source}: missing columns {sorted(missing_cols)}")
    if "split" in pred.columns:
        wrong = sorted(set(pred["split"].astype(str)) - {split})
        if wrong:
            raise InputValidationError(f"{source}: split column says {wrong}, expected only '{split}'")
    ids = pred["trans_num"]
    if ids.isna().any() or (ids.astype(str).str.strip() == "").any():
        raise InputValidationError(f"{source}: empty trans_num")
    dup = ids[ids.duplicated()].unique()
    if len(dup):
        raise InputValidationError(f"{source}: {len(dup)} duplicated trans_num: {_preview(dup)}")
    pred_ids, label_ids = set(ids.astype(str)), set(labels["trans_num"].astype(str))
    absent = label_ids - pred_ids
    if absent:
        raise InputValidationError(
            f"{source}: {len(absent)} of {len(label_ids)} {split} transactions have no prediction: {_preview(sorted(absent))}")
    extra = pred_ids - label_ids
    if extra:
        raise InputValidationError(
            f"{source}: {len(extra)} predictions are not in the {split} split (wrong split?): {_preview(sorted(extra))}")
    check_arrays(np.zeros(len(pred), dtype=int), pd.to_numeric(pred["score"], errors="coerce").to_numpy())


def check_split_hash(dataset, lock, data_dir=None):
    """The split on disk must be the split the thresholds were locked on."""
    if dataset == "mock":
        d = Path(data_dir or ROOT / "data" / "samples")
        manifest = pd.read_csv(d / "mock_split_manifest.csv", dtype={"trans_num": str, "split": str})
    else:
        path = ROOT / "data" / "splits" / "split_manifest.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        manifest = pd.read_parquet(path, columns=["trans_num", "split"])
    found = stable_split_hash(manifest)
    if found != lock.get("split_hash"):
        raise InputValidationError(
            f"split hash {found[:12]}… differs from lock.json {str(lock.get('split_hash'))[:12]}…: "
            "these labels are not the split the thresholds were locked on")


def load_labels(dataset, split, data_dir=None):
    if dataset == "mock":
        d = Path(data_dir or ROOT / "data" / "samples")
        tx = pd.read_csv(d / "mock_transactions.csv", dtype={"trans_num": str})
        man = pd.read_csv(d / "mock_split_manifest.csv", dtype={"trans_num": str})
        df = tx.merge(man, on="trans_num")
        df = df[df["split"] == split]
    else:
        path = ROOT / "data" / "splits" / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        df = pd.read_parquet(path, columns=["trans_num", "is_fraud", "timestamp"])
    df = df[["trans_num", "is_fraud", "timestamp"]].copy()
    df["trans_num"] = df["trans_num"].astype("string")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    check_labels(df, split)
    return df


def top_k_metrics(y, scores, k):
    """Precision@K and Recall@K; ties at the cut are broken by original row order."""
    y, scores = check_arrays(y, scores)
    if int(k) < 1:
        raise InputValidationError(f"K must be at least 1, got {k}")
    k = int(min(k, len(y)))
    order = np.argsort(-scores, kind="mergesort")[:k]
    tp = int(y[order].sum())
    return {"k": k, "tp_at_k": tp,
            "precision_at_k": tp / k if k else 0.0,
            "recall_at_k": tp / y.sum() if y.sum() else 0.0}


def at_threshold(y, scores, timestamps, threshold):
    y, scores = check_arrays(y, scores)
    timestamps = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    if len(timestamps) != len(y) or timestamps.isna().any():
        raise InputValidationError("timestamps must be present for every transaction")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise InputValidationError(f"threshold must be in [0, 1], got {threshold}")
    alert = scores >= threshold
    days = max((timestamps.max() - timestamps.min()).total_seconds() / 86400, 1e-9)
    tp = int(np.sum(alert & (y == 1)))
    fp = int(np.sum(alert & (y == 0)))
    return {
        "threshold": float(threshold),
        "alerts": int(alert.sum()),
        "days": round(days, 2),
        "alerts_per_day": alert.sum() / days,
        "tp": tp,
        "fp": fp,
        "fraud_caught_per_day": tp / days,
        "false_alerts_per_caught_fraud": fp / tp if tp else np.inf,
        "frauds_per_100_alerts": 100 * tp / alert.sum() if alert.sum() else 0.0,
    }


def plot_precision_at_k(curves, out_path, n_fraud, split):
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
    for i, (name, prec) in enumerate(curves.items()):
        k = np.arange(1, len(prec) + 1)
        ax.plot(k, prec, color=SERIES_COLORS[i], linewidth=2, label=name)
    ax.axvline(n_fraud, color=TEXT_MUTED, linestyle="--", linewidth=1)
    ax.text(n_fraud, 0.02, f" K = số fraud ({n_fraud:,})", fontsize=8, color=TEXT_MUTED)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("K = số cảnh báo được xem xét (thang log)")
    ax.set_ylabel("Precision@K")
    ax.set_title(f"Precision@K trên {split}", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_operational(dataset="sparkov", base=None, data_dir=None, splits=("validation", "test")):
    base = Path(base or ROOT / "results" / "evaluation" / dataset / "ablation")
    lock = json.loads((base / "lock.json").read_text(encoding="utf-8"))
    if lock.get("dataset") not in (None, dataset):
        raise InputValidationError(f"lock.json is for dataset '{lock.get('dataset')}', not '{dataset}'")
    check_split_hash(dataset, lock, data_dir)
    out_dir = base / "operational"
    out_dir.mkdir(parents=True, exist_ok=True)

    topk_rows, thr_rows = [], []
    for split in splits:
        labels = load_labels(dataset, split, data_dir).set_index("trans_num")
        curves = {}
        for name in CONFIGS:
            pred_path = base / "predictions" / f"{name}_{split}.csv"
            if not pred_path.is_file():
                raise FileNotFoundError(f"Missing {pred_path}; run run_ablation first.")
            pred = pd.read_csv(pred_path, dtype={"trans_num": "string", "split": "string"})
            check_predictions(pred, labels.reset_index(), split, source=pred_path.name)
            lab = labels.reindex(pred["trans_num"])
            y = lab["is_fraud"].astype(int).to_numpy()
            s = pred["score"].astype(float).to_numpy()

            # A budget smaller than one alert (tiny splits) has no K to report.
            ks = sorted(k for k in set(FIXED_K + [int(y.sum())] + [int(round(b * len(y))) for b in BUDGETS]) if k >= 1)
            for k in ks:
                row = {"config": name, "split": split, "n": len(y), "n_fraud": int(y.sum())}
                budget = [b for b in BUDGETS if int(round(b * len(y))) == k]
                row["k_definition"] = (f"budget {budget[0]:.1%}" if budget
                                       else "K = n_fraud" if k == int(y.sum()) else "fixed")
                row.update(top_k_metrics(y, s, k))
                topk_rows.append(row)

            thr_rows.append({"config": name, "split": split,
                             **at_threshold(y, s, lab["timestamp"], lock["models"][name]["threshold"])})

            order = np.argsort(-s, kind="mergesort")
            hits = np.cumsum(y[order])[: min(20000, len(y))]
            curves[name] = hits / np.arange(1, len(hits) + 1)
        plot_precision_at_k(curves, out_dir / f"precision_at_k_{split}.png", int(y.sum()), split)

    pd.DataFrame(topk_rows).to_csv(out_dir / "precision_recall_at_k.csv", index=False, lineterminator="\n")
    pd.DataFrame(thr_rows).to_csv(out_dir / "alert_volume_at_threshold.csv", index=False, lineterminator="\n")
    print(f"OPERATIONAL METRICS COMPLETED -> {out_dir}")
    return pd.DataFrame(topk_rows), pd.DataFrame(thr_rows)


def run():
    parser = argparse.ArgumentParser(description="Precision@K / Recall@K and alert volume for M1–M4")
    parser.add_argument("--dataset", choices=["sparkov", "mock"], default="sparkov")
    args = parser.parse_args()
    topk, thr = run_operational(args.dataset)
    pd.set_option("display.width", 200)
    print(thr.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
