"""V-01: consistency audit of the evaluation protocol and result files (owner: Khoa).

Static checks read only files committed in the repository. With --with-data
the script also recomputes AP from committed validation predictions and checks
temporal order and card overlap on the local Sparkov splits.

    python -m src.evaluation.audit                # committed files only
    python -m src.evaluation.audit --with-data    # + checks that need data/splits

Writes results/evaluation/sparkov/audit/v01_checks.csv and prints a summary.
Exit code is 1 if any check FAILs.
"""

import argparse
import glob
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SPLIT_HASH = "aabb7d14153b48bc353dc84d25b624cce1b74f321edb74edfc6138ba08faf5b8"
ROWS = {"train": 1037340, "validation": 259335, "test": 555719}
FRAUD = {"train": 5968, "validation": 1538, "test": 2145}
SEED = 42
AP_TOL = 1e-9

# Experiment registry from the plan (R3â€“R5).
REGISTRY = {
    "E1": ("results/baseline/sparkov/metrics.csv", "lr", "baseline_v1", "none"),
    "E2": ("results/baseline/sparkov/metrics.csv", "rf", "baseline_v1", "none"),
    "E3": ("results/baseline/sparkov/metrics.csv", "lgbm", "baseline_v1", "none"),
    "E4": ("results/behavioral/sparkov/metrics.csv", "lr", "behavioral_v1", "none"),
    "E5": ("results/behavioral/sparkov/metrics.csv", "rf", "behavioral_v1", "none"),
    "E6": ("results/behavioral/sparkov/metrics.csv", "lgbm", "behavioral_v1", "none"),
    "E7": ("results/imbalance/sparkov/behavioral_v1/metrics.csv", "lgbm", "behavioral_v1", "undersampling"),
    "E8": ("results/imbalance/sparkov/behavioral_v1/metrics.csv", "lgbm", "behavioral_v1", "oversampling"),
    "E9": ("results/imbalance/sparkov/behavioral_v1/metrics.csv", "lgbm", "behavioral_v1", "class_weight"),
    "E10": ("results/imbalance/sparkov/baseline_v1/metrics.csv", "lgbm", "baseline_v1", "oversampling"),
}
ABL = "results/evaluation/sparkov/ablation"


class Audit:
    def __init__(self):
        self.rows = []

    def add(self, check_id, area, status, detail):
        self.rows.append({"check": check_id, "area": area, "status": status, "detail": detail})

    def ok(self, check_id, area, cond, detail_ok, detail_bad, bad="FAIL"):
        self.add(check_id, area, "PASS" if cond else bad, detail_ok if cond else detail_bad)


def read_csv(rel):
    return pd.read_csv(ROOT / rel)


def tracked_files(pattern):
    try:
        out = subprocess.check_output(["git", "ls-files", pattern], cwd=ROOT, text=True)
        return [line for line in out.splitlines() if line]
    except (subprocess.CalledProcessError, OSError):
        return sorted(Path(p).relative_to(ROOT).as_posix() for p in glob.glob(str(ROOT / pattern), recursive=True))


def sha256_normalized(path):
    """Hash with LF line endings so Windows (CRLF) and git-normalized copies agree."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def is_ancestor(commit):
    try:
        return subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=ROOT,
                              capture_output=True).returncode == 0
    except OSError:
        return None


def rates(tp, fp, tn, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return precision, recall, f1, fpr


# --------------------------------------------------------------------------- checks

def check_experiment_files(a):
    metric_files = sorted({p for p in tracked_files("results/**/metrics.csv") if "/mock/" not in p})
    frames = {p: read_csv(p) for p in metric_files}

    bad_hash = [p for p, f in frames.items() if "split_hash" in f and (f["split_hash"] != EXPECTED_SPLIT_HASH).any()]
    a.ok("C01", "split", not bad_hash, f"{len(frames)} metrics files, all split_hash = aabb7d14â€¦",
         f"split_hash khÃ¡c chuáº©n á»Ÿ: {bad_hash}")

    bad_seed = [p for p, f in frames.items() if "seed" in f and (f["seed"] != SEED).any()]
    bad_rows = [p for p, f in frames.items()
                if ("train_rows" in f and (f["train_rows"] != ROWS["train"]).any())
                or ("validation_rows" in f and (f["validation_rows"] != ROWS["validation"]).any())]
    a.ok("C02", "protocol", not bad_seed and not bad_rows, "seed = 42, train/validation rows Ä‘Ãºng á»Ÿ má»i file",
         f"seed lá»‡ch: {bad_seed}; sá»‘ dÃ²ng lá»‡ch: {bad_rows}")

    registry, problems = {}, []
    for eid, (rel, model, fs, strategy) in REGISTRY.items():
        f = frames.get(rel)
        if f is None:
            problems.append(f"{eid}: thiáº¿u {rel}")
            continue
        sel = f[(f["model_id"] == model) & (f["feature_set"] == fs) & (f["strategy"] == strategy)]
        if "experiment_id" in f:
            sel = sel[sel["experiment_id"] == eid]
        if len(sel) != 1:
            problems.append(f"{eid}: {len(sel)} dÃ²ng khá»›p")
            continue
        registry[eid] = sel.iloc[0]
    a.ok("C03", "registry", not problems, "E1â€“E10 má»—i thÃ­ nghiá»‡m cÃ³ Ä‘Ãºng 1 dÃ²ng vá»›i model/feature/strategy Ä‘Ãºng plan",
         "; ".join(problems))

    unregistered = [p for p, f in frames.items()
                    if p not in {r[0] for r in REGISTRY.values()} and "experiment_id" not in f
                    and not p.startswith("results/imbalance/sparkov/metrics.csv")]
    if unregistered:
        a.add("C04", "registry", "WARN",
              "CÃ³ káº¿t quáº£ ngoÃ i E1â€“E10, khÃ´ng cÃ³ experiment_id: " + ", ".join(unregistered)
              + ". Coi lÃ  khÃ¡m phÃ¡, khÃ´ng dÃ¹ng Ä‘á»ƒ chá»n A/B.")
    else:
        a.add("C04", "registry", "PASS", "KhÃ´ng cÃ³ káº¿t quáº£ ngoÃ i danh má»¥c E1â€“E10")

    commits = sorted({c for f in frames.values() if "commit_hash" in f for c in f["commit_hash"].astype(str)})
    missing = [c[:7] for c in commits if is_ancestor(c) is False]
    a.ok("C05", "provenance", not missing, f"{len(commits)} commit Ä‘Æ°á»£c ghi Ä‘á»u cÃ³ trong lá»‹ch sá»­ main",
         f"commit khÃ´ng cÃ³ trong lá»‹ch sá»­: {missing}", bad="WARN")
    return frames, registry


def check_cross_file_ap(a, frames, registry):
    pairs = []
    s1 = read_csv("results/evaluation/sparkov/validation/validation_metrics.csv").set_index("run_id")
    for run_id, eid in (("lr", "E1"), ("rf", "E2"), ("lgbm", "E3")):
        pairs.append((f"S1 {run_id} vs {eid}", s1.loc[run_id, "pr_auc"], registry[eid]["average_precision"]))
    pilot = frames["results/imbalance/sparkov/metrics.csv"].set_index("strategy")
    for strategy in ("undersampling", "oversampling", "class_weight"):
        pairs.append((f"S1 lgbm_{strategy} vs pilot", s1.loc[f"lgbm_{strategy}", "pr_auc"],
                      pilot.loc[strategy, "average_precision"]))
    pairs.append(("pilot oversampling vs E10", pilot.loc["oversampling", "average_precision"],
                  registry["E10"]["average_precision"]))

    abl = read_csv(f"{ABL}/validation/ablation_validation.csv").set_index("config")
    for m, eid in (("M1", "E3"), ("M2", "E6"), ("M3", "E10"), ("M4", "E8")):
        pairs.append((f"{m} retrained vs {eid}", abl.loc[m, "pr_auc"], registry[eid]["average_precision"]))
        pairs.append((f"{m} reported_validation_ap vs {eid}", abl.loc[m, "reported_validation_ap"],
                      registry[eid]["average_precision"]))

    bad = [f"{name}: {x:.12f} â‰  {y:.12f}" for name, x, y in pairs if abs(float(x) - float(y)) > AP_TOL]
    a.ok("C06", "consistency", not bad, f"{len(pairs)} cáº·p AP giá»¯a cÃ¡c file khá»›p (sai sá»‘ â‰¤ 1e-9)", "; ".join(bad))

    cfg = yaml.safe_load((ROOT / "configs/evaluation.yaml").read_text(encoding="utf-8"))["ablation"]
    bad_cfg = [f"{m}: {cfg['configs'][m]['reported_validation_ap']} â‰  {registry[c['experiment_id']]['average_precision']}"
               for m, c in cfg["configs"].items()
               if abs(cfg["configs"][m]["reported_validation_ap"] - registry[c["experiment_id"]]["average_precision"]) > AP_TOL]
    a.ok("C07", "consistency", not bad_cfg, "AP tham chiáº¿u trong configs/evaluation.yaml khá»›p file E3/E6/E8/E10",
         "; ".join(bad_cfg))

    # A and B must be the validation argmax inside the pre-declared candidate sets.
    a_best = max(("E4", "E5", "E6"), key=lambda e: registry[e]["average_precision"])
    b_best = max(("E7", "E8", "E9"), key=lambda e: registry[e]["average_precision"])
    a.ok("C08", "selection",
         registry[a_best]["model_id"] == cfg["model_id"] and registry[b_best]["strategy"] == cfg["strategy_b"],
         f"A = {cfg['model_id']} ({a_best}) vÃ  B = {cfg['strategy_b']} ({b_best}) Ä‘Ãºng lÃ  AP validation cao nháº¥t",
         f"A/B trong config khÃ´ng khá»›p argmax validation ({a_best}, {b_best})")
    gap = registry[b_best]["average_precision"] - sorted(
        registry[e]["average_precision"] for e in ("E7", "E8", "E9"))[-2]
    a.add("C09", "selection", "WARN" if gap < 0.005 else "PASS",
          f"B tháº¯ng chiáº¿n lÆ°á»£c thá»© hai chá»‰ {gap:.4f} AP trÃªn validation, má»™t seed, khÃ´ng cÃ³ khoáº£ng tin cáº­y"
          if gap < 0.005 else f"B tháº¯ng rÃµ ({gap:.4f} AP)")


def check_sampling(a):
    rows = pd.concat([read_csv(p) for p in tracked_files("results/imbalance/sparkov/*/sample_counts.csv")])
    bad = []
    for _, r in rows.iterrows():
        if r["before_total"] != ROWS["train"] or r["before_pos"] != FRAUD["train"]:
            bad.append(f"{r['experiment_id']}: before â‰  train")
        if r["strategy"] in ("undersampling", "oversampling"):
            if abs(r["after_pos"] / r["after_neg"] - 0.1) > 1 / r["after_neg"] + 1e-9:
                bad.append(f"{r['experiment_id']}: tá»· lá»‡ sau resample â‰  0.1")
        elif (r["after_total"], r["after_pos"]) != (r["before_total"], r["before_pos"]):
            bad.append(f"{r['experiment_id']}: class_weight lÃ m Ä‘á»•i sá»‘ máº«u")
    a.ok("C10", "leakage", not bad,
         "Resample chá»‰ trÃªn train (before = 1.037.340 dÃ²ng train), tá»· lá»‡ minority/majority = 0,1",
         "; ".join(bad))


def check_lock(a):
    lock = json.loads((ROOT / ABL / "lock.json").read_text(encoding="utf-8"))
    cfg_all = yaml.safe_load((ROOT / "configs/evaluation.yaml").read_text(encoding="utf-8"))
    cfg = cfg_all["ablation"]
    abl_v = read_csv(f"{ABL}/validation/ablation_validation.csv").set_index("config")
    abl_t = read_csv(f"{ABL}/test/ablation_test.csv").set_index("config")

    problems = []
    if lock["selected_on"] != "validation" or lock["threshold_method"] != "target_fpr":
        problems.append("phÆ°Æ¡ng phÃ¡p/split chá»n ngÆ°á»¡ng")
    if float(lock["target_fpr"]) != float(cfg_all["threshold"]["target_fpr"]):
        problems.append("target_fpr khÃ¡c config")
    if lock["split_hash"] != EXPECTED_SPLIT_HASH:
        problems.append("split_hash")
    if lock["model_A"] != cfg["model_id"] or lock["strategy_B"] != cfg["strategy_b"]:
        problems.append("A/B khÃ¡c config")
    for m, info in lock["models"].items():
        c = cfg["configs"][m]
        if (info["feature_set"], info["strategy"], info["experiment_id"]) != (c["feature_set"], c["strategy"], c["experiment_id"]):
            problems.append(f"{m}: cáº¥u hÃ¬nh khÃ¡c config")
        t_json = json.loads((ROOT / ABL / "validation/thresholds" / f"{m}.json").read_text(encoding="utf-8"))
        if t_json["selected_on"] != "validation":
            problems.append(f"{m}: threshold JSON khÃ´ng chá»n trÃªn validation")
        values = {info["threshold"], t_json["threshold"], abl_v.loc[m, "threshold"], abl_t.loc[m, "threshold"]}
        if max(values) - min(values) > 1e-12:
            problems.append(f"{m}: ngÆ°á»¡ng khÃ´ng giá»‘ng nhau giá»¯a lock/JSON/validation/test")
    a.ok("C11", "threshold", not problems,
         "lock.json, threshold JSON, báº£ng validation vÃ  báº£ng test dÃ¹ng Ä‘Ãºng 4 ngÆ°á»¡ng chá»n trÃªn validation",
         "; ".join(problems))

    order_ok = lock.get("test_evaluated") and lock["locked_utc"] < lock.get("test_evaluated_utc", "")
    a.ok("C12", "test lock", bool(order_ok),
         f"KhÃ³a {lock['locked_utc']} trÆ°á»›c khi cháº¥m test {lock.get('test_evaluated_utc')}",
         "Thá»© tá»± khÃ³a / cháº¥m test khÃ´ng há»£p lá»‡")

    commit_ok = is_ancestor(lock["commit_hash"])
    a.ok("C13", "provenance", commit_ok is not False,
         f"Commit code trong lock ({lock['commit_hash'][:7]}) náº±m trong lá»‹ch sá»­ main",
         f"Commit {lock['commit_hash'][:7]} trong lock khÃ´ng cÃ³ trong lá»‹ch sá»­", bad="WARN")

    raw = sha256_normalized(ROOT / ABL / "test/ablation_test.csv")
    crlf = hashlib.sha256((ROOT / ABL / "test/ablation_test.csv").read_bytes()
                          .replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
    expected = lock.get("test_results_sha256")
    if raw == expected:
        a.add("C14", "test lock", "PASS", "test_results_sha256 khá»›p file ablation_test.csv")
    elif crlf == expected:
        a.add("C14", "test lock", "WARN",
              "test_results_sha256 chá»‰ khá»›p khi Ä‘á»•i xuá»‘ng dÃ²ng sang CRLF: file Ä‘Æ°á»£c ghi trÃªn Windows, "
              "git chuáº©n hÃ³a thÃ nh LF. Ná»™i dung khÃ´ng Ä‘á»•i; nÃªn bÄƒm theo LF.")
    else:
        a.add("C14", "test lock", "FAIL", "ablation_test.csv khÃ¡c vá»›i báº£n Ä‘Ã£ bÄƒm lÃºc cháº¥m test")
    return lock, abl_v, abl_t


def check_tables(a, abl_v, abl_t, target_fpr):
    bad = []
    for name, table, split in (("validation", abl_v, "validation"), ("test", abl_t, "test")):
        for m, r in table.iterrows():
            tp, fp, tn, fn = (int(r[k]) for k in ("tp", "fp", "tn", "fn"))
            if tp + fp + tn + fn != ROWS[split] or tp + fn != FRAUD[split]:
                bad.append(f"{name} {m}: tá»•ng/fraud sai")
            p, rc, f1, fpr = rates(tp, fp, tn, fn)
            for key, val in (("precision", p), ("recall", rc), ("f1", f1), ("fpr", fpr)):
                if abs(r[key] - val) > 1e-12:
                    bad.append(f"{name} {m}: {key}")
    s1 = read_csv("results/evaluation/sparkov/validation/validation_metrics.csv")
    for _, r in s1.iterrows():
        tp, fp, tn, fn = (int(r[k]) for k in ("tp", "fp", "tn", "fn"))
        if tp + fp + tn + fn != ROWS["validation"] or tp + fn != FRAUD["validation"]:
            bad.append(f"S1 {r['run_id']}: tá»•ng/fraud sai")
    a.ok("C15", "metrics", not bad,
         "Precision/Recall/F1/FPR trong má»i báº£ng tÃ­nh láº¡i Ä‘Ãºng tá»« TP/FP/TN/FN; tá»•ng dÃ²ng vÃ  sá»‘ fraud Ä‘Ãºng tá»«ng split",
         "; ".join(bad))

    over = [m for m, r in abl_v.iterrows() if r["fpr"] > target_fpr] + \
           [r["run_id"] for _, r in s1.iterrows() if r["fpr"] > target_fpr]
    a.ok("C16", "threshold", not over, f"Má»i ngÆ°á»¡ng chá»n trÃªn validation cÃ³ FPR â‰¤ {target_fpr:g}",
         f"FPR vÆ°á»£t má»¥c tiÃªu: {over}")

    drift = ", ".join(f"{m} {r['fpr']:.4f}" for m, r in abl_t.iterrows())
    a.add("C17", "threshold", "INFO", f"FPR thá»±c táº¿ trÃªn test táº¡i ngÆ°á»¡ng khÃ³a: {drift} (má»¥c tiÃªu {target_fpr:g})")

    rq = read_csv(f"{ABL}/test/rq_comparisons.csv")
    bad_rq = []
    for _, r in rq.iterrows():
        expected = abl_t.loc[r["compared"], r["metric"]] - abl_t.loc[r["baseline"], r["metric"]]
        if abs(r["diff"] - expected) > 1e-9:
            bad_rq.append(f"{r['rq']} {r['metric']}")
        if not (r["ci_low"] <= r["diff"] <= r["ci_high"]) and abs(r["diff"]) > 1e-12:
            bad_rq.append(f"{r['rq']} {r['metric']}: diff ngoÃ i CI")
    a.ok("C18", "consistency", not bad_rq,
         f"{len(rq)} dÃ²ng rq_comparisons khá»›p chÃªnh lá»‡ch trong ablation_test.csv",
         "; ".join(bad_rq))


def check_committed_predictions(a):
    paths = [p for p in tracked_files("results/**/*predictions*.csv") if "/mock/" not in p]
    test_rows, bad = [], []
    for p in paths:
        f = pd.read_csv(ROOT / p, usecols=["trans_num", "split"])
        if (f["split"] != "validation").any():
            test_rows.append(p)
        if len(f) != ROWS["validation"] or not f["trans_num"].is_unique:
            bad.append(p)
    a.ok("C19", "test lock", not test_rows, f"{len(paths)} file prediction Ä‘Ã£ commit chá»‰ chá»©a split validation",
         f"CÃ³ dÃ²ng khÃ´ng pháº£i validation trong: {test_rows}")
    a.ok("C20", "consistency", not bad, "Má»—i file prediction cÃ³ Ä‘á»§ 259.335 trans_num duy nháº¥t",
         f"Sai sá»‘ dÃ²ng/trÃ¹ng ID: {bad}")
    size_mb = sum((ROOT / p).stat().st_size for p in paths) / 1e6
    a.add("C21", "repo", "WARN" if size_mb > 20 else "PASS",
          f"{len(paths)} file prediction theo dÃ²ng Ä‘Ã£ commit, tá»•ng {size_mb:.0f} MB. Plan: khÃ´ng commit dá»¯ liá»‡u theo dÃ²ng "
          "náº¿u nhÃ³m chÆ°a cho phÃ©p; nÃªn chuyá»ƒn ra ngoÃ i Git hoáº·c LFS." if size_mb > 20 else "KhÃ´ng cÃ³ prediction lá»›n trong Git")
    return paths


def check_code(a):
    """AP must be sklearn's step-wise Average Precision everywhere, never trapezoidal auc(R, P)."""
    offenders = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        if path.name == "audit.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "precision_recall_curve" in text and "auc(" in text.replace("roc_auc", ""):
            offenders.append(str(path.relative_to(ROOT)))
    users = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")
                   if p.name != "audit.py" and "average_precision" in p.read_text(encoding="utf-8"))
    a.ok("C22", "metrics", not offenders,
         "AP Ä‘Æ°á»£c tÃ­nh báº±ng Average Precision kiá»ƒu báº­c thang (sklearn hoáº·c báº£n tÆ°Æ¡ng Ä‘Æ°Æ¡ng cÃ³ test) á»Ÿ: "
         + ", ".join(users), f"CÃ³ chá»— tÃ­nh PR-AUC báº±ng ná»™i suy hÃ¬nh thang: {offenders}")

    metas = tracked_files("results/**/run_metadata.json")
    bad, nested = [], []
    for p in metas:
        meta = json.loads((ROOT / p).read_text(encoding="utf-8"))
        protocol = meta.get("protocol", {})
        if (meta.get("test_used") or meta.get("test_used_for_model_selection") or meta.get("test_touched")
                or protocol.get("test_allowed")):
            bad.append(p)
        elif meta.get("evaluation_split") == "validation":
            continue
        elif meta.get("test_touched") is False and meta.get("validation_rows") == ROWS["validation"]:
            continue  # IM-03 style metadata: evaluated on validation, test never read
        elif protocol.get("development_holdout") == "validation" and protocol.get("threshold_source") == "tuning":
            nested.append(p)  # TÃº's nested protocol: fit/tuning inside train, validation = holdout
        else:
            bad.append(p)
    a.ok("C23", "test lock", not bad,
         f"{len(metas)} run_metadata.json khÃ´ng dÃ¹ng test: {len(metas) - len(nested)} file cháº¥m trÃªn validation, "
         f"{len(nested)} file theo giao thá»©c lá»“ng (fit/tuning trong train, validation lÃ m holdout)",
         f"CÃ³ láº§n cháº¡y dÃ¹ng test hoáº·c khÃ´ng rÃµ split Ä‘Ã¡nh giÃ¡: {bad}")

    dirty = [p for p in metas
             if str(json.loads((ROOT / p).read_text(encoding="utf-8")).get("git_status", "")).strip()]
    a.add("C24", "provenance", "WARN" if dirty else "PASS",
          ("Cháº¡y khi code chÆ°a commit (git_status khÃ´ng rá»—ng), nÃªn commit_hash ghi trong metadata khÃ´ng chá»©a Ä‘Ãºng code Ä‘Ã£ cháº¡y: "
           + ", ".join(dirty)) if dirty else "Má»i run_metadata cÃ³ git_status sáº¡ch hoáº·c khÃ´ng ghi")


def check_with_data(a, pred_paths):
    from sklearn.metrics import average_precision_score

    split_dir = ROOT / "data" / "splits"
    if not (split_dir / "validation.parquet").is_file():
        a.add("D00", "data", "SKIP", "KhÃ´ng cÃ³ data/splits trÃªn mÃ¡y")
        return
    splits = {s: pd.read_parquet(split_dir / f"{s}.parquet", columns=["trans_num", "cc_num", "timestamp", "is_fraud"])
              for s in ("train", "validation", "test")}

    labels = splits["validation"].set_index(splits["validation"]["trans_num"].astype(str))["is_fraud"]
    bad = []
    for p in pred_paths:
        f = pd.read_csv(ROOT / p, dtype={"trans_num": str})
        metrics = pd.read_csv(Path(ROOT / p).parent / "metrics.csv")
        run = Path(p).name.removesuffix("_predictions.csv")
        model, _, strategy = run.partition("_")
        row = metrics[(metrics["model_id"] == model) & (metrics["strategy"] == (strategy or "none"))]
        ap = average_precision_score(labels.reindex(f["trans_num"]).to_numpy(), f["score"].to_numpy())
        if len(row) != 1 or abs(ap - row["average_precision"].iloc[0]) > AP_TOL:
            bad.append(f"{p}: AP tÃ­nh láº¡i {ap:.6f}")
    a.ok("D01", "consistency", not bad, f"AP tÃ­nh láº¡i tá»« {len(pred_paths)} file prediction khá»›p metrics.csv",
         "; ".join(bad))

    ts = {s: pd.to_datetime(f["timestamp"]) for s, f in splits.items()}
    order = ts["train"].max() < ts["validation"].min() and ts["validation"].max() < ts["test"].min()
    a.ok("D02", "leakage", order, "train < validation < test theo thá»i gian, khÃ´ng chá»“ng láº¥n",
         "Thá»© tá»± thá»i gian giá»¯a cÃ¡c split bá»‹ vi pháº¡m")

    fraud_cards = {s: set(f.loc[f["is_fraud"] == 1, "cc_num"].astype(str)) for s, f in splits.items()}
    test_cards = fraud_cards["test"]
    seen = test_cards & (fraud_cards["train"] | fraud_cards["validation"])
    share = len(seen) / len(test_cards) if test_cards else 0.0
    a.add("D03", "leakage", "WARN" if share > 0.2 else "INFO",
          f"{len(seen)}/{len(test_cards)} tháº» cÃ³ fraud á»Ÿ test ({share:.1%}) Ä‘Ã£ tá»«ng cÃ³ fraud á»Ÿ train/validation. "
          "KhÃ´ng pháº£i leakage nhÃ£n, nhÆ°ng náº¿u tá»· lá»‡ cao thÃ¬ mÃ´ hÃ¬nh cÃ³ thá»ƒ â€˜nhá»› tháº»â€™ qua feature gáº§n Ä‘á»‹nh danh "
          "(age_at_transaction, merchant).")


def run():
    parser = argparse.ArgumentParser(description="V-01 evaluation protocol audit")
    parser.add_argument("--with-data", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results/evaluation/sparkov/audit/v01_checks.csv")
    args = parser.parse_args()

    a = Audit()
    frames, registry = check_experiment_files(a)
    check_cross_file_ap(a, frames, registry)
    check_sampling(a)
    lock, abl_v, abl_t = check_lock(a)
    target = float(yaml.safe_load((ROOT / "configs/evaluation.yaml").read_text(encoding="utf-8"))["threshold"]["target_fpr"])
    check_tables(a, abl_v, abl_t, target)
    preds = check_committed_predictions(a)
    check_code(a)
    if args.with_data:
        check_with_data(a, preds)

    table = pd.DataFrame(a.rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, lineterminator="\n")
    for r in a.rows:
        print(f"[{r['status']:4}] {r['check']} {r['area']}: {r['detail']}")
    counts = table["status"].value_counts().to_dict()
    print("SUMMARY", counts)
    return 1 if counts.get("FAIL") else 0


if __name__ == "__main__":
    sys.exit(run())
