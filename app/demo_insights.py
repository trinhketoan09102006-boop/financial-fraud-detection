"""Read-only reporting. The DP-02 approval does not cover row-level test exports."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from app.offline_demo import sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/evaluation/sparkov/ablation"
REPORT = BASE / "test/ablation_test.csv"
LOCK = BASE / "lock.json"
SEG = BASE / "error_analysis/segments.csv"
GAIN = SEG.with_name("feature_importance.csv")
PRED = BASE / "predictions/M4_test.csv"
REPLAY = ROOT / ".local_review/reproduced/M4_test.csv"
RECEIPT = REPLAY.with_suffix(".reproduced.json")
RECEIPT_SHA = "858dc619e19539eb69c943c883463ab325f8a5ab172aea6bdd5e3e1788ec1948"


def require(ok):
    if not ok:
        raise ValueError("Nguồn dữ liệu không khớp hồ sơ đã khóa.")


def report(bundle):
    lock = json.loads(LOCK.read_bytes())
    require(lock["test_evaluated"] and lock["selected_on"] == "validation"
            and lock["dataset"] == "sparkov" and lock["model_A"] == "lgbm"
            and lock["split_hash"] == bundle["split_hash"]
            and sha256_file(REPORT) == lock["test_results_sha256"])
    df = pd.read_csv(REPORT, converters={"threshold":float}).set_index("config")
    require(df.index.is_unique)
    require(set(df.index) == set(lock["models"]) == {"M1","M2","M3","M4"})
    for key, r in df.iterrows():
        m = lock["models"][key]
        require(all(m[k] == r[k] for k in ("experiment_id","feature_set","strategy","threshold"))
                and r.split == "test" and r.model_id == "lgbm"
                and r.tp+r.fn == r.n_fraud and r.tp+r.fn+r.tn+r.fp == r.n
                and np.allclose([r.precision,r.recall,r.fpr,r.alert_rate,r.f1],
                                [r.tp/(r.tp+r.fp),r.tp/r.n_fraud,r.fp/(r.fp+r.tn),
                                 (r.tp+r.fp)/r.n,2*r.tp/(2*r.tp+r.fp+r.fn)]))
    require(all(lock["models"]["M4"][k] == bundle[k] for k in
                ("model_sha256","experiment_id","feature_set","strategy")))
    return df.sort_index(), lock


def segments(kind, r):
    s = pd.read_csv(SEG)
    s = s[(s.config=="M4") & (s.segment_type==kind)].copy()
    require(s.segment.is_unique and all(s[k].sum()==r[k] for k in ("n","n_fraud","tp","fp","fn")))
    return s.assign(alerts=s.tp+s.fp)


def check_rows(path, r, test_ids, labels=None, *, expected_model="M4"):
    # Structural audit only. Passing it does not authorize publication.
    p = pd.read_csv(path, dtype={"trans_num":str}, converters={"score":float},
                    usecols=["trans_num","split","score","model_id"])
    require(len(p)==len(test_ids)==r.n and p.trans_num.is_unique and p.trans_num.notna().all()
            and set(p.trans_num)==set(test_ids) and p.model_id.eq(expected_model).all()
            and p.split.eq("test").all() and p.score.between(0,1).all())
    p["alert"] = p.score >= r.threshold
    require(p.alert.sum()==r.tp+r.fp)
    if labels is not None:
        p = p.merge(labels[["trans_num","is_fraud"]],on="trans_num",how="left",validate="1:1")
        require(p.is_fraud.isin([0,1]).all())
        for a,y,k in [(1,1,"tp"),(1,0,"fp"),(0,0,"tn"),(0,1,"fn")]:
            require(((p.alert==a)&(p.is_fraud==y)).sum()==r[k])
    return p


def replay_receipt(r,lock):
    require(sha256_file(RECEIPT)==RECEIPT_SHA)
    receipt=json.loads(RECEIPT.read_bytes())
    require(receipt["model_sha256"]==lock["models"]["M4"]["model_sha256"]
            and receipt["split_hash"]==lock["split_hash"]
            and receipt["threshold"]==r.threshold and receipt["rows"]==r.n
            and receipt["csv_sha256"]==sha256_file(REPLAY)
            and all(receipt["metrics"][k]==r[k] for k in ("tp","fp","tn","fn")))
    return receipt
