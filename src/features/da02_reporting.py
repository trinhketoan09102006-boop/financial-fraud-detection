"""Generate DA-02 figures, Vietnamese research report, and provenance metadata."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features.feature_importance_analysis import (
    BEHAVIORAL_GROUPS,
    EXPECTED_SPLIT_HASH,
    INPUT_NAMES,
    ROOT,
    SOURCE_SNAPSHOTS,
    build_analysis_tables,
    load_experiment_results,
)


DA01_SHA = "c6be9cb0c80a361ebd0b17c1009252c05ff7e535"
FA01_SHA = "f071e18ddb6c79b90934dd9f1ed75452e48cdba1"
TW01_SHA = "8680bb62d06504652ea6df3497fe96a2565a2c6c"
IMPORTANCE_RESULT_COMMIT = "89864ded8e05360c4fa6d053605755cbc4be2bb6"
MODEL_LOCK_SOURCE_COMMIT = "96097865d365a86d27b70d9ab022f470cab29a76"
CONFIG_COLORS = {"M1": "#4676a9", "M2": "#56a36c", "M3": "#dd9b3d", "M4": "#b65d68"}
GROUP_COLORS = {
    "Frequency": "#4477AA",
    "Amount": "#EE6677",
    "Temporal": "#228833",
    "Novelty": "#CCBB44",
}
OUTPUT_DIR = ROOT / "results" / "features" / "da02"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_PATH = ROOT / "docs" / "trung" / "final_research" / "DA02_FEATURE_IMPORTANCE_REPORT.md"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_text(args: list[str]) -> str | None:
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)


def _plot_top(frame: pd.DataFrame, metric: str, output: Path) -> None:
    share, rank = ("gain_share", "gain_rank") if metric == "Gain" else ("split_share", "split_rank")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for ax, model in zip(axes.flat, ("M1", "M2", "M3", "M4")):
        part = frame.loc[frame["config"] == model].sort_values([rank, "feature"]).head(12).sort_values(share)
        ax.barh(part["feature"], part[share], color=CONFIG_COLORS[model])
        ax.set_title(f"{model} · {metric}", loc="left")
        ax.set_xlabel("Normalized share within model")
        _style(ax)
    fig.suptitle(f"Top features by {metric} Importance", fontsize=14)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_groups(frame: pd.DataFrame, output: Path) -> None:
    groups = ("Baseline", *BEHAVIORAL_GROUPS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, column, title in (
        (axes[0], "gain_share_sum", "Normalized Gain"),
        (axes[1], "split_share_sum", "Normalized Split"),
    ):
        x = np.arange(len(groups))
        width = 0.19
        for index, model in enumerate(("M1", "M2", "M3", "M4")):
            part = frame.loc[frame["config"] == model].set_index("feature_group")
            ax.bar(x + (index - 1.5) * width, [part.loc[g, column] for g in groups],
                   width, label=model, color=CONFIG_COLORS[model])
        ax.set_xticks(x, groups, rotation=15, ha="right")
        ax.set_ylabel("Share within model")
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, ncol=2)
        _style(ax)
    fig.suptitle("Normalized tree importance by feature group", fontsize=14)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_ablation(frame: pd.DataFrame, output: Path) -> None:
    part = frame.loc[frame["feature_group"] != "All behavioral"]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for row in part.itertuples():
        ax.scatter(row.m4_normalized_gain_share, row.fa_tuning_ap_delta_vs_fa0,
                   s=80, color=GROUP_COLORS[row.feature_group], edgecolor="white")
        ax.annotate(row.feature_group, (row.m4_normalized_gain_share, row.fa_tuning_ap_delta_vs_fa0),
                    xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("M4 normalized Gain share")
    ax.set_ylabel("FA tuning AP delta vs FA0")
    ax.set_title("Tree usage and ablation AP: descriptive comparison", loc="left")
    ax.text(0, -0.18, "Different quantities; this plot is not a causal or significance test.",
            transform=ax.transAxes, fontsize=8)
    _style(ax)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_windows(frame: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    features = ("txn_count_1h", "txn_count_24h", "txn_count_7d")
    for ax, model in zip(axes, ("M2", "M4")):
        part = frame.loc[frame["config"] == model].set_index("feature").reindex(features)
        x = np.arange(3)
        width = 0.34
        ax.bar(x - width / 2, part["normalized_gain_share"], width, label="Gain", color="#4477AA")
        ax.bar(x + width / 2, part["normalized_split_share"], width, label="Split", color="#EE6677")
        ax.set_xticks(x, ["1h", "24h", "7d"])
        ax.set_title(model, loc="left")
        ax.set_xlabel("Card transaction count window")
        ax.set_ylabel("Normalized share")
        ax.legend(frameon=False)
        _style(ax)
    fig.suptitle("Frequency window importance", fontsize=14)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _pct(value: float) -> str:
    return f"{float(value):.2%}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    result = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    result.extend("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |" for row in rows)
    return "\n".join(result)


def _write_report(
    tables: dict[str, pd.DataFrame], protocol: dict[str, Any], data: dict[str, Any]
) -> None:
    importance = tables["feature_importance_by_model"]
    top_rows = []
    for model in ("M1", "M2", "M3", "M4"):
        part = importance.loc[importance["config"] == model].sort_values(["gain_rank", "feature"]).head(10)
        gain = ", ".join(f"{r.feature} ({_pct(r.gain_share)})" for r in part.itertuples())
        part = importance.loc[importance["config"] == model].sort_values(["split_rank", "feature"]).head(10)
        split = ", ".join(f"{r.feature} ({_pct(r.split_share)})" for r in part.itertuples())
        top_rows.append([model, gain, split])

    group_rows = []
    grouped = tables["behavioral_group_importance"]
    for model in ("M2", "M4"):
        part = grouped.loc[grouped["config"] == model].set_index("feature_group")
        for group in BEHAVIORAL_GROUPS:
            row = part.loc[group]
            group_rows.append([model, group, str(int(row["feature_count_present"])),
                               _pct(row["gain_share_sum"]),
                               _pct(row["mean_normalized_gain_per_present_feature"]),
                               _pct(row["split_share_sum"]),
                               _pct(row["mean_normalized_split_per_present_feature"])])

    comparisons = tables["model_importance_comparison"]
    comparison_rows = []
    for pair in ("M2 minus M1", "M4 minus M3", "M3 minus M1", "M4 minus M2"):
        part = comparisons.loc[(comparisons["comparison"] == pair) & (comparisons["comparison_level"] == "group")]
        for row in part.itertuples():
            comparison_rows.append([pair, row.item,
                                    f"{row.gain_share_delta_right_minus_left * 100:+.2f} pp",
                                    f"{row.split_share_delta_right_minus_left * 100:+.2f} pp"])

    relationship = tables["ablation_importance_relationship"]
    fa_rows = []
    for row in relationship.itertuples():
        if row.feature_group != "All behavioral":
            fa_rows.append([row.feature_group, row.fa_experiment_id, f"{row.fa_tuning_ap:.4f}",
                            f"{row.fa_tuning_ap_delta_vs_fa0:+.4f}",
                            f"{row.fa_development_holdout_ap_delta_vs_fa0:+.4f}",
                            _pct(row.m4_normalized_gain_share)])

    temporal = tables["temporal_window_importance"]
    tw = temporal.iloc[0]
    relation = tables["ablation_importance_relationship"]
    freq = relation.loc[relation["feature_group"] == "Frequency"].iloc[0]
    amount = relation.loc[relation["feature_group"] == "Amount"].iloc[0]
    temporal_relation = relation.loc[relation["feature_group"] == "Temporal"].iloc[0]
    novelty = relation.loc[relation["feature_group"] == "Novelty"].iloc[0]
    all_fa = relation.loc[relation["feature_group"] == "All behavioral"].iloc[0]
    fa_single = relation.loc[relation["feature_group"] != "All behavioral"].sort_values(
        ["fa_tuning_rank", "feature_group"]
    ).iloc[0]
    da_findings = data["snapshots"]["da01_key_findings.csv"]
    missing = da_findings.loc[da_findings["behavioral_pattern"] == "amt_ratio thiếu"].iloc[0]
    cold_start = da_findings.loc[
        da_findings["behavioral_pattern"].str.startswith("Cold-start:")
    ].iloc[0]
    if int(missing["sample_count"]) != int(cold_start["sample_count"]) or int(
        missing["fraud_count"]
    ) != int(cold_start["fraud_count"]):
        raise ValueError("DA-01 missing-ratio and cold-start counts do not agree in the pinned source.")
    parameter_text = ", ".join(
        f"{name}={value}" for name, value in protocol["lightgbm_parameters"].items()
    )
    window_rows = []
    for row in temporal.loc[temporal["config"] == "M4"].itertuples():
        window_rows.append([row.feature, _pct(row.normalized_gain_share), _pct(row.normalized_split_share),
                            str(row.in_tw1_single_1h_design), str(row.in_tw4_combined_window_design)])

    figure_root = "../../../results/features/da02/figures"
    text = f"""# DA-02 — Feature Importance and Model Interpretation

## 1. Mục tiêu

Mô tả cách M1–M4 sử dụng feature theo Gain và Split; đối chiếu với nghiên cứu DA-01, FA-01 và TW-01. Đây là diễn giải mô tả model, không phải ước lượng quan hệ nhân quả.

## 2. Nguồn và protocol

M1/M3 dùng baseline gồm 9 feature gốc; M2/M4 bổ sung đúng 10 behavioral features. M1/M2 dùng strategy none, M3/M4 dùng oversampling. Cả bốn cấu hình dùng cùng LightGBM hyperparameters: {parameter_text}; seed {protocol["seed"]}, model ID {protocol["model_id"]}. Study lock và validation summary cùng xác nhận model identity; model binaries không hiện diện nên binary SHA chưa được kiểm tra lại.

Threshold method là target FPR={protocol["target_fpr"]:.3f}, được khóa trên validation. Mỗi cấu hình có {protocol["validation_rows"]:,} validation rows, trong đó {protocol["validation_fraud_rows"]:,} fraud. Split hash giữ nguyên {EXPECTED_SPLIT_HASH}. AP (Average Precision) validation lần lượt là {float(importance.loc[importance["config"] == "M1", "model_pr_auc"].iloc[0]):.6f}, {float(importance.loc[importance["config"] == "M2", "model_pr_auc"].iloc[0]):.6f}, {float(importance.loc[importance["config"] == "M3", "model_pr_auc"].iloc[0]):.6f} và {float(importance.loc[importance["config"] == "M4", "model_pr_auc"].iloc[0]):.6f}; training time lấy từ validation summary đã lưu.

Importance source là results/evaluation/sparkov/ablation/error_analysis/feature_importance.csv. Producer cộng one-hot columns về source feature. Gain là tổng gain reduction của các split dùng feature; Split là số lần feature được dùng. Mỗi metric được chuẩn hóa trong từng model: Gain chia tổng Gain, Split chia tổng Split. Raw Gain giữa models không được so sánh trực tiếp. Group total và mean share per feature được báo riêng để kiểm soát khác biệt số feature.

Source importance được ghi trong một commit có cả test evaluation/error analysis. Tuy nhiên DA-02 chỉ đọc bảng importance, config, lock metadata và validation summary; không mở test result files hay test labels. Hàm producer tính feature importance từ booster statistics, không dùng nhãn.

## 3. Top features

{_markdown_table(["Model", "Top 10 Gain (normalized share)", "Top 10 Split (normalized share)"], top_rows)}

![Top Gain importance]({figure_root}/importance_top_gain_by_model.png)

![Top Split importance]({figure_root}/importance_top_split_by_model.png)

## 4. Nhóm hành vi

Mapping theo feature contract: Frequency gồm ba txn_count windows; Amount gồm hist_amt_mean, hist_amt_std, amt_ratio; Temporal gồm txn_recency và hour_deviation; Novelty gồm is_new_merchant và is_new_category. Chín feature gốc được giữ thành nhóm Baseline riêng. Mapping chi tiết và checksum nằm trong metadata.

{_markdown_table(["Model", "Group", "n", "Total Gain", "Mean Gain/feature", "Total Split", "Mean Split/feature"], group_rows)}

![Normalized importance by group]({figure_root}/behavioral_group_importance.png)

Mỗi group total là tổng share của các feature trong nhóm. Mean share/feature được tính riêng; các số này mô tả tree usage trong model, không phải đóng góp độc lập vào AP.

## 5. So sánh M1–M4

M2−M1 và M4−M3 so sánh việc thêm behavioral features trong mỗi sampling condition. M3−M1 và M4−M2 so sánh oversampling trong mỗi feature set.

{_markdown_table(["Pair, right minus left", "Group", "Delta Gain share (pp)", "Delta Split share (pp)"], comparison_rows)}

M3−M1 có group-level delta bằng 0 vì cả hai cấu hình chỉ có nhóm Baseline và tổng normalized share của nhóm đó bằng 100%. Điều này không có nghĩa importance của từng feature giống nhau; xem các dòng feature trong model_importance_comparison.csv.

## 6. Liên hệ DA-01 và FA-01

DA-01 association excerpts: Frequency — {freq.da01_association_excerpt}; Amount — {amount.da01_association_excerpt}; Temporal — {temporal_relation.fa_da01_evidence}; Novelty — {novelty.da01_association_excerpt}. Đây là các lát cắt mô tả trên train, không phải predictive performance. Trong train cụ thể, toàn bộ {int(missing["sample_count"]):,} giao dịch thiếu amt_ratio thuộc cold-start, gồm {int(missing["fraud_count"]):,} fraud và {int(missing["sample_count"] - missing["fraud_count"]):,} non-fraud. Không khái quát rằng thiếu amt_ratio luôn đồng nghĩa cold-start.

{_markdown_table(["Group", "FA", "Tuning AP", "Delta tuning AP vs FA0", "Delta holdout AP vs FA0", "M4 Gain share"], fa_rows)}

FA2 có tuning delta {amount.fa_tuning_ap_delta_vs_fa0:+.4f} và development holdout delta {amount.fa_development_holdout_ap_delta_vs_fa0:+.4f}; behavioral Amount normalized Gain share là {_pct(amount.m4_normalized_gain_share)} trong M4. FA{int(fa_single.fa_experiment_id[-1])} là nhóm đơn có rank tuning cao nhất trong các nhóm hành vi; FA5 có tuning AP delta {all_fa.fa_tuning_ap_delta_vs_fa0:+.4f}. Các kết quả không cần ép phải trùng: EDA association, tree importance và ablation AP đo các hiện tượng khác nhau. Feature interaction, sampling và độ ổn định theo development split là giới hạn cần cân nhắc.

![Importance and FA ablation AP]({figure_root}/importance_ablation_relationship.png)

## 7. Liên hệ TW-01

TW1 = baseline + count 1h; TW4 = baseline + count 1h, 24h và 7d. AP tuning / development holdout của TW1 là {tw.tw1_tuning_ap:.6f} / {tw.tw1_development_holdout_ap:.6f}; TW4 là {tw.tw4_tuning_ap:.6f} / {tw.tw4_development_holdout_ap:.6f}. AP của TW4 cao hơn TW1 trên cả hai split đã báo cáo. Các holdout numbers chỉ được mô tả, không dùng để chọn lại feature hoặc threshold.

{_markdown_table(["M4 count feature", "Gain share", "Split share", "In TW1", "In TW4"], window_rows)}

Importance của M2/M4 không xác lập đóng góp riêng của từng cửa sổ vào TW1/TW4 AP. Các thí nghiệm có protocol khác nhau.

![Temporal window tree importance]({figure_root}/temporal_window_importance.png)

## 8. Phát hiện và giới hạn

1. Feature gốc chiếm phần lớn tree usage trong các model; một behavioral group có share nhỏ vẫn có thể đi cùng ablation AP tăng.
2. FA5 có tuning AP delta {all_fa.fa_tuning_ap_delta_vs_fa0:+.4f}; nhóm đơn có rank tuning cao nhất là FA{int(fa_single.fa_experiment_id[-1])}. FA2 holdout delta là {amount.fa_development_holdout_ap_delta_vs_fa0:+.4f}, nên tuning result riêng không chứng minh lợi ích ổn định.
3. Cả ba frequency windows được model M4 sử dụng với mức normalized share khác nhau; đây không phải kiểm định độc lập.
4. Không có kiểm định statistical significance, permutation importance, causal attribution hoặc retraining.
5. Model binaries không có; identity chỉ xác nhận ở mức metadata. Importance gốc không được tái sinh trong DA-02.
6. Các bảng DA-01/FA-01/TW-01 cần cho cross-analysis đã được snapshot dưới results/features/da02/inputs. Pinned commits hiện truy cập được, nhưng refs có thể bị xóa theo chính sách repository; snapshot làm đầu vào DA-02 độc lập với tuổi thọ refs đó.
7. Full pytest suite chưa chạy; chỉ targeted DA-02 tests.

## 9. Tái lập

Từ repository root, với dependencies hiện có:

~~~powershell
python -m src.features.da02_reporting
python -m pytest tests/test_feature_importance_analysis.py -q
~~~

CLI chỉ đọc metadata/model configs, study lock, validation summary, feature importance summary và sáu snapshot CSV. CLI chỉ ghi results/features/da02/ cùng báo cáo này; không cần model binaries hoặc raw/split data.

**Test labels accessed:** No
**Models retrained:** No
**Metadata/checksums:** [results/features/da02/metadata.json](../../../results/features/da02/metadata.json)
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text, encoding="utf-8")


def _metadata(
    protocol: dict[str, Any], tables: dict[str, pd.DataFrame], data: dict[str, Any]
) -> dict[str, Any]:
    paths = dict(INPUT_NAMES)
    paths.update({f"snapshot:{name}": f"results/features/da02/inputs/{name}" for name in SOURCE_SNAPSHOTS})
    hashes = {name: _sha256(ROOT / path) for name, path in INPUT_NAMES.items()}
    hashes.update({f"snapshot:{name}": _sha256(OUTPUT_DIR / "inputs" / name) for name in SOURCE_SNAPSHOTS})
    hashes.update({
        "src/features/feature_importance_analysis.py": _sha256(ROOT / "src/features/feature_importance_analysis.py"),
        "src/features/da02_reporting.py": _sha256(ROOT / "src/features/da02_reporting.py"),
        "tests/test_feature_importance_analysis.py": _sha256(ROOT / "tests/test_feature_importance_analysis.py"),
    })
    refs = {
        "DA-01": (DA01_SHA, "origin/trung/da01-behavioral-mining"),
        "FA-01": (FA01_SHA, "origin/trung/fa01-feature-ablation-analysis"),
        "TW-01": (TW01_SHA, "origin/trung/tw01-temporal-window-analysis"),
    }
    ref_status = {
        name: {
            "pinned_commit": sha,
            "remote_tracking_ref": ref,
            "ref_currently_points_to_pinned_commit": _git_text(["rev-parse", ref]) == sha,
        }
        for name, (sha, ref) in refs.items()
    }
    baseline = list(data["feature_config"]["features"]["numeric"]) + list(
        data["feature_config"]["features"]["categorical"]
    )
    output_paths = [*TABLE_DIR.glob("*.csv"), *FIGURE_DIR.glob("*.png"), REPORT_PATH]
    return {
        "analysis": "DA-02 feature importance and model interpretation",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "branch": _git_text(["branch", "--show-current"]),
        "base_main_sha": _git_text(["merge-base", "HEAD", "origin/main"]),
        "split_hash": EXPECTED_SPLIT_HASH,
        "protocol": protocol,
        "feature_group_mapping": {"Baseline": baseline, **{k: list(v) for k, v in BEHAVIORAL_GROUPS.items()}},
        "importance_normalization": {
            "gain_share": "gain divided by sum of gain within the config",
            "split_share": "split count divided by total split count within the config",
            "rank": "descending within config; ties receive minimum rank",
            "comparison": "normalized share/rank only; raw Gain is not compared across models",
            "group": "sum of normalized shares and mean share per present feature",
        },
        "source_provenance": {
            "importance_result_commit": IMPORTANCE_RESULT_COMMIT,
            "locked_model_source_commit": MODEL_LOCK_SOURCE_COMMIT,
            "cross_analysis_commits": {
                "DA-01": DA01_SHA, "FA-01": FA01_SHA, "TW-01": TW01_SHA
            },
            "cross_analysis_refs_at_generation": ref_status,
            "snapshot_inputs_included": True,
            "retention_note": "Pinned commits may become unreachable after branch deletion; required cross-analysis tables are snapshotted in this branch.",
            "source_paths": paths,
            "source_sha256": hashes,
        },
        "metadata_self_hash": "omitted to avoid recursive checksum",
        "scope": {
            "test_labels_accessed": False,
            "test_result_tables_read": False,
            "models_retrained": False,
            "permutation_importance_run": False,
            "production_artifacts_overwritten": False,
            "full_pytest_suite": "NOT_RUN; targeted DA-02 tests only",
        },
        "not_verified": [
            "Model binaries are absent; binary hashes in the lock were not checked against files.",
            "The original importance summary was not regenerated because training data and model binaries were not loaded.",
            "No statistical significance or causal attribution was tested.",
        ],
        "output_sha256": {
            path.relative_to(ROOT).as_posix(): _sha256(path) for path in output_paths
        },
    }


def generate() -> dict[str, Any]:
    """Generate tables, five figures, report, and metadata from committed summaries."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    data = load_experiment_results(ROOT)
    tables, protocol = build_analysis_tables(data)
    for name, frame in tables.items():
        frame.to_csv(TABLE_DIR / f"{name}.csv", index=False)
    importance = tables["feature_importance_by_model"]
    _plot_top(importance, "Gain", FIGURE_DIR / "importance_top_gain_by_model.png")
    _plot_top(importance, "Split", FIGURE_DIR / "importance_top_split_by_model.png")
    _plot_groups(tables["behavioral_group_importance"], FIGURE_DIR / "behavioral_group_importance.png")
    _plot_ablation(tables["ablation_importance_relationship"], FIGURE_DIR / "importance_ablation_relationship.png")
    _plot_windows(tables["temporal_window_importance"], FIGURE_DIR / "temporal_window_importance.png")
    _write_report(tables, protocol, data)
    metadata_path = OUTPUT_DIR / "metadata.json"
    metadata_path.write_text(
        json.dumps(_metadata(protocol, tables, data), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {"tables": tables, "protocol": protocol, "metadata": metadata_path}


def main() -> None:
    result = generate()
    print(f"DA-02 generated {len(result['tables'])} tables, 5 figures, report, and metadata.")


if __name__ == "__main__":
    main()
