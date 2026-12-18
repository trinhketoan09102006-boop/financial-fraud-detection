"""Error analysis on test at the locked thresholds (owner: Khoa).

Outputs (in results/evaluation/<dataset>/ablation/error_analysis/):
    segments.csv               TP/FN/FP, recall, precision, FPR by segment, M1 and M4
    disagreement_m1_m4.csv     frauds caught by both / only M4 / only M1 / neither
    cases_*.csv                concrete FN, FP and "only M4" cases with context
    feature_importance.csv     LightGBM gain, one-hot columns summed back to the source feature
    alert_explanations.csv     per-case feature contributions (LightGBM pred_contrib, log-odds)
    alert_explanations.md      the same, as readable text for the report / demo
    feature_importance.png, recall_by_category.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .plots import GRID, SERIES_COLORS, TEXT, TEXT_MUTED, _style  # noqa: E402


CONFIG_COLORS = dict(zip(["M1", "M2", "M3", "M4"], SERIES_COLORS))
AMOUNT_BINS = [0, 10, 50, 200, 500, 1000, np.inf]
AMOUNT_LABELS = ["<10", "10–50", "50–200", "200–500", "500–1000", "≥1000"]
HOUR_BINS = [-1, 5, 11, 17, 23]
HOUR_LABELS = ["00–05h", "06–11h", "12–17h", "18–23h"]
N_CASES = 20


def _test_context(data, test_ids):
    ctx = data["behavioral_v1"]["context"].copy()
    ctx["trans_num"] = ctx["trans_num"].astype(str)
    ctx = ctx.set_index("trans_num").reindex(test_ids.astype(str).to_numpy())
    if ctx["amt"].isna().any():
        raise ValueError("Missing context rows for some test transactions.")
    return ctx.reset_index()


def _segments(ctx):
    seg = pd.DataFrame(index=ctx.index)
    seg["category"] = ctx["category"].astype(str)
    seg["amount"] = pd.cut(ctx["amt"], AMOUNT_BINS, labels=AMOUNT_LABELS, right=False).astype(str)
    seg["hour"] = pd.cut(ctx["hour"], HOUR_BINS, labels=HOUR_LABELS).astype(str)
    seg["history"] = np.where(ctx["txn_recency"].isna(), "cold-start (chưa có lịch sử)", "có lịch sử")
    c24 = ctx["txn_count_24h"].fillna(0)
    seg["txn_count_24h"] = pd.cut(c24, [-1, 0, 2, 5, np.inf], labels=["0", "1–2", "3–5", "≥6"]).astype(str)
    return seg


def _segment_table(y, alerts, seg, configs):
    rows = []
    for name in configs:
        a = alerts[name]
        for col in seg.columns:
            for value, idx in seg.groupby(col).groups.items():
                yi, ai = y[idx], a[idx]
                tp = int(np.sum(ai & (yi == 1)))
                fn = int(np.sum(~ai & (yi == 1)))
                fp = int(np.sum(ai & (yi == 0)))
                tn = int(np.sum(~ai & (yi == 0)))
                rows.append({
                    "config": name, "segment_type": col, "segment": value,
                    "n": int(len(idx)), "n_fraud": tp + fn, "tp": tp, "fn": fn, "fp": fp,
                    "recall": tp / (tp + fn) if tp + fn else np.nan,
                    "precision": tp / (tp + fp) if tp + fp else np.nan,
                    "fpr": fp / (fp + tn) if fp + tn else np.nan,
                })
    return pd.DataFrame(rows)


def _original_feature(name, categorical):
    """Map a transformed column name back to its source feature."""
    prefix, _, short = name.rpartition("__") if "__" in name else ("", "", name)
    if prefix.startswith("num"):
        return short  # e.g. numeric__merchant_distance_km stays numeric
    for col in categorical:
        if short == col or short.startswith(f"{col}_"):
            return col
    return short


def _feature_importance(pipelines, lock, data):
    rows = []
    for name, pipe in pipelines.items():
        prep = pipe.named_steps["preprocessor"]
        clf = pipe.named_steps["classifier"]
        categorical = data[lock["models"][name]["feature_set"]]["categorical"]
        names = prep.get_feature_names_out()
        gain = clf.booster_.feature_importance(importance_type="gain")
        split = clf.booster_.feature_importance(importance_type="split")
        frame = pd.DataFrame({"feature": [_original_feature(n, categorical) for n in names],
                              "gain": gain, "split": split})
        agg = frame.groupby("feature", as_index=False)[["gain", "split"]].sum()
        agg["gain_share"] = agg["gain"] / agg["gain"].sum()
        agg["config"] = name
        rows.append(agg.sort_values("gain", ascending=False))
    return pd.concat(rows, ignore_index=True)[["config", "feature", "gain", "gain_share", "split"]]


def _contributions(pipe, X_rows, categorical):
    """Per-row contributions in log-odds, aggregated to source features."""
    prep = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]
    Xt = prep.transform(X_rows)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    contrib = clf.predict(Xt, pred_contrib=True)
    names = [_original_feature(n, categorical) for n in prep.get_feature_names_out()] + ["(bias)"]
    frame = pd.DataFrame(contrib, columns=range(len(names)))
    frame.columns = names
    return frame.T.groupby(level=0).sum().T


def _explain_cases(pipe, X_test, ctx, cases, categorical, top_k=5):
    rows, text = [], []
    if cases.empty:
        return pd.DataFrame(), ""
    positions = cases["_pos"].to_numpy()
    contrib = _contributions(pipe, X_test.iloc[positions], categorical)
    for i, (_, case) in enumerate(cases.iterrows()):
        c = contrib.iloc[i].drop("(bias)")
        top = c.reindex(c.abs().sort_values(ascending=False).index)[:top_k]
        lines = []
        for feat, val in top.items():
            raw = X_test.iloc[positions[i]][feat]
            shown = f"{raw:.4g}" if isinstance(raw, (int, float, np.floating)) and pd.notna(raw) else str(raw)
            rows.append({"case_type": case["case_type"], "trans_num": case["trans_num"],
                         "score_M4": case["score_M4"], "is_fraud": int(case["is_fraud"]),
                         "feature": feat, "value": shown, "contribution_logodds": float(val)})
            lines.append(f"  - `{feat}` = {shown}: {'+' if val >= 0 else '−'}{abs(val):.2f} log-odds")
        text.append(
            f"**{case['case_type']}** · `{case['trans_num']}` · {case['category']} · "
            f"{case['amt']:.2f} USD · score M4 = {case['score_M4']:.4f} · "
            f"nhãn = {'gian lận' if case['is_fraud'] == 1 else 'bình thường'}\n" + "\n".join(lines)
        )
    return pd.DataFrame(rows), "\n\n".join(text)


def _plot_importance(fi, out_path, config="M4", top=19):
    d = fi[fi["config"] == config].sort_values("gain_share", ascending=True).tail(top)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(d) + 1.2), dpi=150)
    ax.barh(d["feature"], d["gain_share"], color=CONFIG_COLORS[config], height=0.6)
    for y, v in enumerate(d["gain_share"]):
        ax.text(v + 0.003, y, f"{v:.1%}", va="center", fontsize=7, color=TEXT_MUTED)
    ax.set_xlabel("Tỷ trọng gain")
    ax.set_title(f"Feature importance ({config}, LightGBM gain)", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_recall_by_category(segments, out_path, configs=("M1", "M4")):
    cat = segments[(segments["segment_type"] == "category") & (segments["n_fraud"] > 0)]
    d = cat.pivot(index="segment", columns="config", values="recall")[list(configs)]
    n_fraud = cat[cat["config"] == configs[0]].set_index("segment")["n_fraud"]
    d = d.loc[d[configs[-1]].sort_values().index]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(d) + 1.6), dpi=150)
    y = np.arange(len(d))
    h = 0.38
    for i, name in enumerate(configs):
        ax.barh(y + (0.5 - i) * h, d[name], height=h - 0.04, color=CONFIG_COLORS[name], label=name)
    ax.set_yticks(y, [f"{c} (n={int(n_fraud[c])})" for c in d.index], fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Recall tại ngưỡng khóa (test); n = số vụ gian lận")
    ax.set_title("Recall theo category: M1 và M4", color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.0),
              ncol=len(configs))
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_error_analysis(data, lock, pipelines, test_scores, test_ids, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("  error analysis ...", flush=True)

    y = data["behavioral_v1"]["splits"]["test"]["y"].to_numpy()
    ctx = _test_context(data, test_ids)
    alerts = {n: test_scores[n] >= float(lock["models"][n]["threshold"]) for n in test_scores}

    seg = _segments(ctx)
    segments = _segment_table(y, alerts, seg, list(test_scores))
    segments.to_csv(out_dir / "segments.csv", index=False)

    fraud = y == 1
    a1, a4 = alerts["M1"], alerts["M4"]
    disagreement = pd.DataFrame([
        {"group": "fraud", "outcome": "cả M1 và M4 bắt được", "count": int(np.sum(fraud & a1 & a4))},
        {"group": "fraud", "outcome": "chỉ M4 bắt được", "count": int(np.sum(fraud & ~a1 & a4))},
        {"group": "fraud", "outcome": "chỉ M1 bắt được", "count": int(np.sum(fraud & a1 & ~a4))},
        {"group": "fraud", "outcome": "cả hai bỏ sót", "count": int(np.sum(fraud & ~a1 & ~a4))},
        {"group": "normal", "outcome": "cả hai báo nhầm", "count": int(np.sum(~fraud & a1 & a4))},
        {"group": "normal", "outcome": "chỉ M4 báo nhầm", "count": int(np.sum(~fraud & ~a1 & a4))},
        {"group": "normal", "outcome": "chỉ M1 báo nhầm", "count": int(np.sum(~fraud & a1 & ~a4))},
    ])
    disagreement.to_csv(out_dir / "disagreement_m1_m4.csv", index=False)

    base = ctx.copy()
    base["_pos"] = np.arange(len(base))
    base["is_fraud"] = y
    base["score_M1"] = test_scores["M1"]
    base["score_M4"] = test_scores["M4"]
    picks = {
        "FN của M4 (gian lận bị bỏ sót, score thấp nhất)":
            base[fraud & ~a4].sort_values("score_M4").head(N_CASES),
        "FP của M4 (báo nhầm, score cao nhất)":
            base[~fraud & a4].sort_values("score_M4", ascending=False).head(N_CASES),
        "Chỉ M4 bắt được (M1 bỏ sót)":
            base[fraud & a4 & ~a1].sort_values("score_M4", ascending=False).head(N_CASES),
        "TP của M4 (cảnh báo đúng, score cao nhất)":
            base[fraud & a4].sort_values("score_M4", ascending=False).head(N_CASES),
    }
    file_names = {
        "FN của M4 (gian lận bị bỏ sót, score thấp nhất)": "cases_fn_m4.csv",
        "FP của M4 (báo nhầm, score cao nhất)": "cases_fp_m4.csv",
        "Chỉ M4 bắt được (M1 bỏ sót)": "cases_only_m4.csv",
        "TP của M4 (cảnh báo đúng, score cao nhất)": "cases_tp_m4.csv",
    }
    for label, frame in picks.items():
        frame.drop(columns="_pos").to_csv(out_dir / file_names[label], index=False)

    fi = _feature_importance(pipelines, lock, data)
    fi.to_csv(out_dir / "feature_importance.csv", index=False)
    _plot_importance(fi, out_dir / "feature_importance.png", "M4")
    _plot_recall_by_category(segments, out_dir / "recall_by_category.png")

    # Explain 3 cases of each kind with M4's own feature contributions.
    explain = pd.concat(
        [frame.head(3).assign(case_type=label) for label, frame in picks.items()],
        ignore_index=True,
    )
    X_test = data["behavioral_v1"]["splits"]["test"]["X"]
    contrib, text = _explain_cases(pipelines["M4"], X_test, ctx, explain,
                                   data["behavioral_v1"]["categorical"])
    contrib.to_csv(out_dir / "alert_explanations.csv", index=False)
    (out_dir / "alert_explanations.md").write_text(
        "# Giải thích cảnh báo (M4, đóng góp theo log-odds của LightGBM)\n\n"
        "Dương = đẩy về phía gian lận, âm = đẩy về phía bình thường. "
        "Cột phân loại one-hot được cộng gộp về feature gốc.\n\n" + text + "\n",
        encoding="utf-8",
    )
    return {"segments": segments, "disagreement": disagreement, "feature_importance": fi}
