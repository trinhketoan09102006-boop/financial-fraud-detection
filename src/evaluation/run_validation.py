"""Evaluate prediction CSVs on validation and lock thresholds (owner: Khoa).

Example (Sparkov):
    python -m src.evaluation.run_validation \
        --labels data/splits/validation.parquet \
        --predictions results/baseline/sparkov/*_predictions.csv \
                      results/imbalance/sparkov/*_predictions.csv

Example (mock, no real data needed):
    python -m src.evaluation.run_validation --dataset mock

Outputs (default results/evaluation/<dataset>/validation/):
    validation_metrics.csv   one row per run (results template)
    thresholds/<run_id>.json locked threshold per run, used later on test
    pr_curves.png            PR curves with the chosen operating points
    confusion_matrices.png   confusion matrix at the chosen threshold
"""

import argparse
import glob
import subprocess
from pathlib import Path

import pandas as pd

from .metrics import attach_labels, evaluate, threshold_metrics
from .plots import plot_confusion_matrices, plot_pr_curves, plot_pr_panels
from .threshold import load_evaluation_config, save_threshold, select_threshold, threshold_for_fpr


ROOT = Path(__file__).resolve().parents[2]

# Column order of the results template.
TEMPLATE_COLUMNS = [
    "run_id", "model_id", "feature_set", "strategy", "split",
    "n", "n_fraud", "fraud_rate", "pr_auc", "roc_auc",
    "threshold_method", "target_fpr", "threshold",
    "precision", "recall", "f1", "fpr", "alert_rate", "tp", "fp", "tn", "fn",
]
META_COLUMNS = ["seed", "split_hash", "commit_hash", "train_seconds", "eval_commit"]


def get_commit_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def read_table(path):
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={"trans_num": "string"})


def load_mock_labels():
    tx = pd.read_csv(ROOT / "data/samples/mock_transactions.csv", dtype={"trans_num": "string"})
    manifest = pd.read_csv(ROOT / "data/samples/mock_split_manifest.csv", dtype={"trans_num": "string"})
    merged = tx.merge(manifest, on="trans_num", how="left", validate="one_to_one")
    return merged.loc[merged["split"] == "validation", ["trans_num", "is_fraud"]]


def run_id_from_path(path):
    return Path(path).name.removesuffix("_predictions.csv")


def find_run_metadata(pred_path, model_id):
    """Look up training metadata in metrics.csv next to the prediction file."""
    metrics_path = Path(pred_path).parent / "metrics.csv"
    if not metrics_path.is_file():
        return {}

    table = pd.read_csv(metrics_path)
    run_id = run_id_from_path(pred_path)
    for _, row in table.iterrows():
        strategy = str(row.get("strategy", "none"))
        expected = row["model_id"] if strategy == "none" else f"{row['model_id']}_{strategy}"
        if expected == run_id and row["model_id"] == model_id:
            return {
                "feature_set": row.get("feature_set"),
                "strategy": strategy,
                "seed": row.get("seed"),
                "split_hash": row.get("split_hash"),
                "commit_hash": row.get("commit_hash"),
                "train_seconds": row.get("train_seconds"),
                "reported_ap": row.get("average_precision"),
            }
    return {}


def expand(patterns):
    paths = []
    for pattern in patterns:
        matched = sorted(glob.glob(str(pattern)))
        if not matched:
            raise FileNotFoundError(f"No prediction files match: {pattern}")
        paths.extend(matched)
    return paths


def run():
    parser = argparse.ArgumentParser(description="Validation evaluation and threshold locking.")
    parser.add_argument("--dataset", choices=["mock", "sparkov"], default="sparkov")
    parser.add_argument("--labels", type=Path, default=None,
                        help="Parquet/CSV with trans_num and is_fraud for validation.")
    parser.add_argument("--predictions", nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    config = load_evaluation_config(args.config) if args.config else load_evaluation_config()
    method = config["threshold"]["method"]
    target_fpr = float(config["threshold"]["target_fpr"])
    report_fprs = [float(x) for x in config["threshold"].get("report_fprs", [])]

    if args.dataset == "mock":
        labels = load_mock_labels()
        patterns = args.predictions or [str(ROOT / "results/imbalance/mock/*_predictions.csv")]
    else:
        labels_path = args.labels or ROOT / "data/splits/validation.parquet"
        if not Path(labels_path).is_file():
            raise FileNotFoundError(f"Missing {labels_path}. Ask Toan for validated Sparkov splits.")
        labels = read_table(labels_path)
        patterns = args.predictions or [
            str(ROOT / "results/baseline/sparkov/*_predictions.csv"),
            str(ROOT / "results/imbalance/sparkov/*_predictions.csv"),
        ]

    out_dir = args.output_dir or ROOT / "results" / "evaluation" / args.dataset / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_commit = get_commit_hash()

    rows, curves = [], []
    for pred_path in expand(patterns):
        preds = read_table(pred_path)
        merged = attach_labels(preds, labels)

        splits = merged["split"].unique()
        if list(splits) != ["validation"]:
            raise ValueError(f"{pred_path}: expected only validation rows, got {splits}")

        model_id = str(merged["model_id"].iloc[0])
        run_id = run_id_from_path(pred_path)
        meta = find_run_metadata(pred_path, model_id)
        y, s = merged["is_fraud"].to_numpy(), merged["score"].to_numpy()

        record = select_threshold(y, s, method=method, target_fpr=target_fpr)
        row = {
            "run_id": run_id,
            "model_id": model_id,
            "feature_set": meta.get("feature_set", "unknown"),
            "strategy": meta.get("strategy", "unknown"),
            "split": "validation",
            "threshold_method": method,
            "target_fpr": target_fpr if method == "target_fpr" else None,
            **evaluate(y, s, record["threshold"]),
            **{k: meta.get(k) for k in ("seed", "split_hash", "commit_hash", "train_seconds")},
            "eval_commit": eval_commit,
        }
        for fpr_level in report_fprs:
            t = threshold_for_fpr(y, s, fpr_level)
            row[f"recall_at_fpr_{fpr_level:g}"] = threshold_metrics(y, s, t)["recall"]

        reported = meta.get("reported_ap")
        if reported is not None and abs(row["pr_auc"] - float(reported)) > 1e-9:
            raise ValueError(
                f"{run_id}: AP {row['pr_auc']:.6f} differs from metrics.csv {reported:.6f}; "
                "labels and predictions do not match."
            )

        save_threshold(
            out_dir / "thresholds" / f"{run_id}.json",
            record,
            run_id=run_id,
            model_id=model_id,
            feature_set=row["feature_set"],
            strategy=row["strategy"],
            seed=None if row["seed"] is None else int(row["seed"]),
            split_hash=row["split_hash"],
            eval_commit=eval_commit,
        )

        rows.append(row)
        curves.append({"key": run_id, "label": f"{run_id} (AP {row['pr_auc']:.3f})",
                       "model_id": model_id, "strategy": row["strategy"],
                       "y": y, "score": s, "point": (row["recall"], row["precision"])})
        print(f"{run_id}: AP={row['pr_auc']:.4f}  t={row['threshold']:.4f}  "
              f"P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} "
              f"FPR={row['fpr']:.4f}", flush=True)

    recall_cols = [c for c in rows[0] if c.startswith("recall_at_fpr_")]
    table = pd.DataFrame(rows)[TEMPLATE_COLUMNS + recall_cols + META_COLUMNS]
    table = table.sort_values("pr_auc", ascending=False)
    table.to_csv(out_dir / "validation_metrics.csv", index=False)

    plot_pr_curves(curves, out_dir / "pr_curves.png")

    # Report figure: (a) models without balancing, (b) strategies on the best model.
    no_balance = [c for c in curves if c["strategy"] == "none"]
    if no_balance:
        best_model = max(no_balance, key=lambda c: float(c["label"].split("AP ")[1].rstrip(")")))["model_id"]
    else:
        best_model = curves[0]["model_id"]
    strategies = [c for c in curves if c["model_id"] == best_model]
    plot_pr_panels(
        [("(a) Mô hình nền, không cân bằng", no_balance),
         (f"(b) Chiến lược cân bằng trên {best_model}", strategies)],
        out_dir / "pr_curves_panels.png",
    )
    plot_confusion_matrices(rows, out_dir / "confusion_matrices.png")
    print(f"VALIDATION EVALUATION COMPLETED -> {out_dir}")


if __name__ == "__main__":
    run()