"""Sprint 2 ablation M1–M4: lock on validation, then evaluate on test (owner: Khoa).

Two stages, in this order:

1. validate  Train M1–M4 on train (same code path as Tú/Tùng), check that the
             validation AP reproduces E3/E6/E10/E8, choose each threshold on
             validation (target FPR), save models + thresholds, write lock.json.
2. test      Read lock.json only (no re-selection), score test once, report
             PR-AUC / Precision / Recall / F1 / FPR at the locked thresholds,
             paired-bootstrap comparisons for RQ1–RQ3, plots, error analysis.

Usage:
    python -m src.evaluation.run_ablation --stage validate
    python -m src.evaluation.run_ablation --stage test
    python -m src.evaluation.run_ablation --stage all          # both, in order
    python -m src.evaluation.run_ablation --dataset mock --stage all

Plan rule: "Không điều chỉnh mô hình hoặc ngưỡng sau khi xem test." Once the
test stage has run, the validate stage refuses to overwrite the lock unless
--force-relock is given (and that must then be reported).
"""

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from src.imbalance.trainer import train_with_imbalance
from src.models.predict import prediction_frame

from . import ablation_data
from .error_analysis import run_error_analysis
from .metrics import evaluate, threshold_metrics
from .plots import plot_confusion_matrices, plot_pr_curves
from .stats import paired_bootstrap
from .threshold import load_evaluation_config, save_threshold, select_threshold, threshold_for_fpr


ROOT = Path(__file__).resolve().parents[2]
CONFIG_ORDER = ["M1", "M2", "M3", "M4"]
LABELS = {
    "M1": "M1 · gốc",
    "M2": "M2 · gốc + hành vi",
    "M3": "M3 · gốc + B",
    "M4": "M4 · gốc + hành vi + B",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(path):
    """Hash a text file with LF endings, so Windows and git checkouts give the same value."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def paths(dataset):
    base = ROOT / "results" / "evaluation" / dataset / "ablation"
    return {
        "base": base,
        "lock": base / "lock.json",
        "validation": base / "validation",
        "test": base / "test",
        "predictions": base / "predictions",
        "errors": base / "error_analysis",
        "models": ROOT / "artifacts" / "models" / "ablation" / dataset,
    }


MOCK_DIR = None  # tests/dry runs may point the mock loader at another sample folder


def load_data(dataset):
    print(f"Loading {dataset} data ...", flush=True)
    if dataset == "mock":
        return ablation_data.load_mock(data_dir=MOCK_DIR)
    return ablation_data.load_sparkov()


def train_config(name, cfg, ablation, data, seed):
    feature_set = cfg["feature_set"]
    d = data[feature_set]
    pipeline, seconds, sample_stats = train_with_imbalance(
        {
            "model_id": ablation["model_id"],
            "strategy": cfg["strategy"],
            "seed": seed,
            "model_config_path": ablation_data.MODEL_CONFIGS[feature_set],
            "numeric_features": d["numeric"],
            "categorical_features": d["categorical"],
        },
        d["splits"]["train"]["X"],
        d["splits"]["train"]["y"],
    )
    print(f"  {name}: trained {feature_set}/{cfg['strategy']} in {seconds:.1f}s "
          f"({sample_stats['after_total']} rows)", flush=True)
    return pipeline, seconds, sample_stats


def score(pipeline, data, feature_set, split, model_id, out_path):
    s = data[feature_set]["splits"][split]
    frame = prediction_frame(pipeline, s["X"], s["ids"], model_id, split)
    if not frame["trans_num"].astype("string").equals(s["ids"].astype("string")):
        raise ValueError("Prediction ID alignment mismatch.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    return s["y"].to_numpy(), frame["score"].to_numpy(), frame


# --------------------------------------------------------------------------- validate

def stage_validate(dataset, config, force_relock=False, allow_ap_mismatch=False):
    p = paths(dataset)
    ablation = config["ablation"]
    target_fpr = float(config["threshold"]["target_fpr"])
    report_fprs = [float(x) for x in config["threshold"].get("report_fprs", [])]
    seed = 42

    if p["lock"].is_file():
        old = json.loads(p["lock"].read_text(encoding="utf-8"))
        if old.get("test_evaluated") and not force_relock:
            raise RuntimeError(
                "lock.json says test was already evaluated. Re-selecting models or thresholds "
                "after seeing test breaks the plan. Use --force-relock only if the group agrees, "
                "and report it."
            )

    data = load_data(dataset)
    for key in ("validation", "predictions", "models"):
        p[key].mkdir(parents=True, exist_ok=True)

    rows, lock_models = [], {}
    for name in CONFIG_ORDER:
        cfg = ablation["configs"][name]
        pipeline, seconds, sample_stats = train_config(name, cfg, ablation, data, seed)

        y, s, _ = score(pipeline, data, cfg["feature_set"], "validation", ablation["model_id"],
                        p["predictions"] / f"{name}_validation.csv")
        record = select_threshold(y, s, method="target_fpr", target_fpr=target_fpr)
        row = {
            "config": name,
            "experiment_id": cfg["experiment_id"],
            "model_id": ablation["model_id"],
            "feature_set": cfg["feature_set"],
            "strategy": cfg["strategy"],
            "split": "validation",
            **evaluate(y, s, record["threshold"]),
        }
        for level in report_fprs:
            row[f"recall_at_fpr_{level:g}"] = threshold_metrics(y, s, threshold_for_fpr(y, s, level))["recall"]
        row["train_seconds"] = seconds
        row["train_rows_after_balancing"] = int(sample_stats["after_total"])

        reported = cfg.get("reported_validation_ap")
        if dataset == "sparkov" and reported is not None:
            diff = abs(row["pr_auc"] - float(reported))
            row["reported_validation_ap"] = float(reported)
            row["ap_diff_vs_report"] = diff
            if diff > float(ablation["ap_fail_tolerance"]) and not allow_ap_mismatch:
                raise ValueError(
                    f"{name}: validation AP {row['pr_auc']:.6f} does not reproduce "
                    f"{cfg['experiment_id']} ({reported:.6f}). Check data/versions before going on."
                )
            if diff > float(ablation["ap_warn_tolerance"]):
                print(f"  WARNING {name}: AP differs from {cfg['experiment_id']} by {diff:.2e}", flush=True)
        rows.append(row)

        model_path = p["models"] / f"{name}.joblib"
        joblib.dump(pipeline, model_path)
        save_threshold(
            p["validation"] / "thresholds" / f"{name}.json", record,
            config=name, experiment_id=cfg["experiment_id"], model_id=ablation["model_id"],
            feature_set=cfg["feature_set"], strategy=cfg["strategy"], seed=seed,
            split_hash=data[cfg["feature_set"]]["split_hash"],
        )
        lock_models[name] = {
            "experiment_id": cfg["experiment_id"],
            "feature_set": cfg["feature_set"],
            "strategy": cfg["strategy"],
            "threshold": record["threshold"],
            "validation_pr_auc": row["pr_auc"],
            "validation_recall": row["recall"],
            "validation_fpr": row["fpr"],
            "model_path": model_path.relative_to(ROOT).as_posix(),
            "model_sha256": sha256_file(model_path),
            "validation_predictions_sha256": sha256_file(p["predictions"] / f"{name}_validation.csv"),
        }
        print(f"  {name}: val AP={row['pr_auc']:.6f}  t={row['threshold']:.6f}  "
              f"R={row['recall']:.4f}  FPR={row['fpr']:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(p["validation"] / "ablation_validation.csv", index=False, lineterminator="\n")

    lock = {
        "locked_utc": now_utc(),
        "dataset": dataset,
        "split_hash": data["behavioral_v1"]["split_hash"],
        "commit_hash": git_commit(),
        "model_A": ablation["model_id"],
        "strategy_B": ablation["strategy_b"],
        "threshold_method": "target_fpr",
        "target_fpr": target_fpr,
        "selected_on": "validation",
        "models": lock_models,
        "test_evaluated": False,
    }
    p["lock"].write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"LOCKED models and thresholds -> {p['lock']}", flush=True)
    return lock


# --------------------------------------------------------------------------- test

def stage_test(dataset, config):
    p = paths(dataset)
    if not p["lock"].is_file():
        raise FileNotFoundError("No lock.json. Run --stage validate first.")
    lock = json.loads(p["lock"].read_text(encoding="utf-8"))
    ablation = config["ablation"]
    report_fprs = [float(x) for x in config["threshold"].get("report_fprs", [])]

    pipelines = {}
    for name in CONFIG_ORDER:
        info = lock["models"][name]
        path = ROOT / info["model_path"]
        if sha256_file(path) != info["model_sha256"]:
            raise ValueError(f"{name}: model file changed after locking.")
        pipelines[name] = joblib.load(path)

    data = load_data(dataset)
    if data["behavioral_v1"]["split_hash"] != lock["split_hash"]:
        raise ValueError("Split hash differs from the locked run.")
    p["test"].mkdir(parents=True, exist_ok=True)

    rows, curves, scores = [], [], {}
    for name in CONFIG_ORDER:
        info = lock["models"][name]
        t = float(info["threshold"])
        y, s, _ = score(pipelines[name], data, info["feature_set"], "test", lock["model_A"],
                        p["predictions"] / f"{name}_test.csv")
        scores[name] = s
        row = {
            "config": name,
            "experiment_id": info["experiment_id"],
            "model_id": lock["model_A"],
            "feature_set": info["feature_set"],
            "strategy": info["strategy"],
            "split": "test",
            "threshold_source": "validation (locked)",
            **evaluate(y, s, t),
        }
        # Threshold-free view of the same ranking (not an operating point).
        for level in report_fprs:
            row[f"test_curve_recall_at_fpr_{level:g}"] = threshold_metrics(
                y, s, threshold_for_fpr(y, s, level))["recall"]
        row["validation_pr_auc"] = info["validation_pr_auc"]
        row["validation_recall"] = info["validation_recall"]
        row["validation_fpr"] = info["validation_fpr"]
        rows.append(row)
        curves.append({"key": name, "label": f"{LABELS[name]} (AP {row['pr_auc']:.3f})",
                       "y": y, "score": s, "point": (row["recall"], row["precision"])})
        print(f"  {name}: test AP={row['pr_auc']:.4f}  P={row['precision']:.3f}  "
              f"R={row['recall']:.3f}  F1={row['f1']:.3f}  FPR={row['fpr']:.4f}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(p["test"] / "ablation_test.csv", index=False, lineterminator="\n")

    y_test = data["behavioral_v1"]["splits"]["test"]["y"].to_numpy()
    # Baseline and behavioral test frames must be the same rows in the same order.
    if not data["baseline_v1"]["splits"]["test"]["ids"].equals(data["behavioral_v1"]["splits"]["test"]["ids"]):
        aligned = _align_scores(data, scores)
        y_test, scores = aligned["y"], aligned["scores"]

    boot = ablation.get("bootstrap", {})
    comp_rows = []
    for rq, (a, b) in ablation["comparisons"].items():
        print(f"  bootstrap {rq}: {b} vs {a} ...", flush=True)
        res = paired_bootstrap(
            y_test, scores[a], scores[b],
            float(lock["models"][a]["threshold"]), float(lock["models"][b]["threshold"]),
            n_boot=int(boot.get("n", 500)), seed=int(boot.get("seed", 42)),
        )
        for metric, r in res.items():
            comp_rows.append({"rq": rq, "baseline": a, "compared": b, "metric": metric, **r,
                              "significant_95": not (r["ci_low"] <= 0 <= r["ci_high"])})
    pd.DataFrame(comp_rows).to_csv(p["test"] / "rq_comparisons.csv", index=False, lineterminator="\n")

    plot_pr_curves(curves, p["test"] / "pr_curves_test.png",
                   title="Precision–Recall trên test (chấm = ngưỡng khóa từ validation)")
    plot_confusion_matrices(
        [{**r, "run_id": LABELS[r["config"]]} for r in rows],
        p["test"] / "confusion_matrices_test.png",
        title="Confusion matrix trên test tại ngưỡng khóa",
    )

    run_error_analysis(
        data=data, lock=lock, pipelines=pipelines,
        test_scores={n: scores[n] for n in CONFIG_ORDER},
        test_ids=data["behavioral_v1"]["splits"]["test"]["ids"],
        out_dir=p["errors"],
    )

    lock["test_evaluated"] = True
    lock["test_evaluated_utc"] = now_utc()
    lock["test_results_sha256"] = sha256_text(p["test"] / "ablation_test.csv")
    lock["test_results_hash_mode"] = "sha256 of LF-normalized text"
    p["lock"].write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TEST EVALUATION COMPLETED -> {p['test']}", flush=True)
    return table


def _align_scores(data, scores):
    """Re-order baseline-feature scores to the behavioral test row order."""
    beh_ids = data["behavioral_v1"]["splits"]["test"]["ids"].astype(str)
    base_ids = data["baseline_v1"]["splits"]["test"]["ids"].astype(str)
    pos = pd.Series(range(len(base_ids)), index=base_ids.to_numpy())
    idx = pos.reindex(beh_ids.to_numpy()).to_numpy()
    if pd.isna(idx).any():
        raise ValueError("Baseline and behavioral test rows differ.")
    out = {}
    for name, s in scores.items():
        fs = "baseline_v1" if name in ("M1", "M3") else "behavioral_v1"
        out[name] = s[idx.astype(int)] if fs == "baseline_v1" else s
    return {"y": data["behavioral_v1"]["splits"]["test"]["y"].to_numpy(), "scores": out}


def run():
    parser = argparse.ArgumentParser(description="M1–M4 ablation: lock on validation, evaluate on test.")
    parser.add_argument("--stage", choices=["validate", "test", "all"], required=True)
    parser.add_argument("--dataset", choices=["sparkov", "mock"], default="sparkov")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--force-relock", action="store_true",
                        help="Allow re-locking after test was evaluated (must be reported).")
    parser.add_argument("--allow-ap-mismatch", action="store_true",
                        help="Do not stop when retrained AP differs from the team's report.")
    parser.add_argument("--mock-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    global MOCK_DIR
    MOCK_DIR = args.mock_dir
    config = load_evaluation_config(args.config) if args.config else load_evaluation_config()
    started = time.perf_counter()
    if args.stage in ("validate", "all"):
        stage_validate(args.dataset, config, args.force_relock, args.allow_ap_mismatch)
    if args.stage in ("test", "all"):
        stage_test(args.dataset, config)
    print(f"Done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    run()
