
"""Visualize frozen LightGBM study results without retraining."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/lightgbm/sparkov"

STUDY_ID = "lightgbm_extended_v1"

HOLDOUT_DIR = BASE / "development_holdout" / STUDY_ID

OUTPUT = BASE / "figures" / f"{STUDY_ID}_reproduced"
SENSITIVITY_DIR = BASE / "sensitivity" / "sensitivity_tuning_v1"
OPTUNA_DIR = BASE / "optimization" / "optuna_tuning_v1"

TUNING_COLOR = "#2563eb"
HOLDOUT_COLOR = "#16a34a"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
})


def save_figure(fig, directory, filename):
    fig.tight_layout(
        rect=(0, 0.12, 1, 0.95)
        if len(fig.axes) == 6
        else None
    )

    fig.savefig(
        directory / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Created: {filename}")


def comparison_bars(
    data,
    labels,
    title,
    directory,
    filename,
):
    x = np.arange(len(data))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5.5))

    tuning = ax.bar(
        x - width / 2,
        data["tuning_ap"],
        width,
        label="Tuning",
        color=TUNING_COLOR,
    )

    holdout = ax.bar(
        x + width / 2,
        data["average_precision"],
        width,
        label="Development holdout",
        color=HOLDOUT_COLOR,
    )

    ax.bar_label(
        tuning, fmt="%.3f", padding=3, fontsize=9
    )

    ax.bar_label(
        holdout, fmt="%.3f", padding=3, fontsize=9
    )

    ax.set_xticks(x, labels)

    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.arange(0, 1.01, 0.2))

    ax.set_ylabel("Average Precision (AP)")
    ax.set_title(title, fontweight="bold", pad=15)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
    )
    ax.grid(axis="x", visible=False)

    save_figure(fig, directory, filename)


def plot_feature_ablation(holdout, directory):
    data = holdout[
        holdout["study"] == "feature_ablation"
    ].set_index("experiment_id").loc[
        ["FA0", "FA1", "FA2", "FA3", "FA4", "FA5"]
    ]

    labels = [
        "FA0\nBaseline",
        "FA1\nFrequency",
        "FA2\nAmount",
        "FA3\nTemporal",
        "FA4\nNovelty",
        "FA5\nFull behavioral",
    ]

    comparison_bars(
        data,
        labels,
        "Behavioral Feature Ablation",
        directory,
        "01_feature_ablation.png",
    )


def plot_sensitivity(holdout, tuning, directory):
    validation = holdout[
        holdout["study"] == "sensitivity"
    ][["experiment_id", "average_precision"]]

    data = tuning.merge(
        validation,
        on="experiment_id",
        suffixes=("_tuning", "_holdout"),
        validate="one_to_one",
    )

    reference = data[
        data["experiment_id"] == "S00"
    ].iloc[0]

    parameters = {
        "num_leaves": 15,
        "max_depth": -1,
        "learning_rate": 0.05,
        "n_estimators": 100,
        "min_child_samples": 20,
        "reg_lambda": 0,
    }

    fig, axes = plt.subplots(
        2, 3, figsize=(15, 9), sharey=True
    )

    for ax, (parameter, base_value) in zip(
        axes.ravel(), parameters.items()
    ):
        subset = data[
            data["parameter"] == parameter
        ].copy()

        baseline = reference.to_dict()
        baseline["parameter_value"] = base_value

        subset = pd.concat(
            [subset, pd.DataFrame([baseline])],
            ignore_index=True,
        )

        if parameter == "max_depth":
            subset["sort_value"] = subset[
                "parameter_value"
            ].replace(-1, np.inf)
        else:
            subset["sort_value"] = subset["parameter_value"]

        subset = subset.sort_values("sort_value")

        labels = []

        for _, row in subset.iterrows():
            value = row["parameter_value"]

            label = (
                "No limit"
                if parameter == "max_depth" and value == -1
                else f"{value:g}"
            )

            if row["experiment_id"] == "S00":
                label += "*"

            labels.append(label)

        x = np.arange(len(subset))

        ax.plot(
            x,
            subset["average_precision_tuning"],
            marker="o",
            linewidth=2,
            color=TUNING_COLOR,
            label="Tuning",
        )

        ax.plot(
            x,
            subset["average_precision_holdout"],
            marker="s",
            linewidth=2,
            color=HOLDOUT_COLOR,
            label="Development holdout",
        )

        ax.set_xticks(x, labels)
        ax.set_ylim(0.45, 1.0)
        ax.set_title(parameter, fontweight="bold")
        ax.set_ylabel("AP")

    fig.suptitle(
        "LightGBM Parameter Sensitivity (OFAT)",
        fontsize=17,
        fontweight="bold",
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=2,
        frameon=False,
    )

    fig.text(
        0.5,
        0.02,
        "* Reference parameter value",
        ha="center",
        fontsize=10,
    )

    fig.subplots_adjust(
        top=0.88,
        bottom=0.14,
        hspace=0.35,
        wspace=0.25,
    )

    save_figure(
        fig,
        directory,
        "02_parameter_sensitivity.png",
    )


def plot_optuna(trials, reference_ap, directory):
    trials = trials[
        trials["state"] == "COMPLETE"
    ].sort_values("trial_number").copy()

    trials["best_so_far"] = trials["objective_ap"].cummax()

    best = trials.loc[trials["objective_ap"].idxmax()]

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.scatter(
        trials["trial_number"],
        trials["objective_ap"],
        s=65,
        color=TUNING_COLOR,
        label="Trial AP",
    )

    ax.plot(
        trials["trial_number"],
        trials["best_so_far"],
        color=HOLDOUT_COLOR,
        linewidth=2,
        label="Best AP so far",
    )

    ax.axhline(
        reference_ap,
        color="#777777",
        linestyle="--",
        label="FA5 reference",
    )

    ax.scatter(
        best["trial_number"],
        best["objective_ap"],
        marker="*",
        color="#dc2626",
        s=220,
        zorder=5,
    )

    ax.annotate(
        f"Best trial {int(best['trial_number'])}\n"
        f"AP = {best['objective_ap']:.4f}",
        xy=(
            best["trial_number"],
            best["objective_ap"],
        ),
        xytext=(45, -35),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->"},
    )

    ax.set_title(
        "Optuna Hyperparameter Optimization History",
        fontweight="bold",
    )

    ax.set_xlabel("Trial number")
    ax.set_ylabel("Tuning AP")
    ax.set_xticks(trials["trial_number"])
    ax.set_ylim(0.75, 0.98)
    ax.legend(loc="lower right")

    save_figure(
        fig,
        directory,
        "03_optuna_history.png",
    )


def plot_temporal_window(holdout, directory):
    data = holdout[
        holdout["study"] == "temporal_window"
    ].set_index("experiment_id").loc[
        ["TW0", "TW1", "TW2", "TW3", "TW4"]
    ]

    comparison_bars(
        data,
        [
            "TW0\nBaseline",
            "TW1\n1 hour",
            "TW2\n24 hours",
            "TW3\n7 days",
            "TW4\nAll windows",
        ],
        "Temporal Window Analysis",
        directory,
        "04_temporal_window.png",
    )


def plot_summary(holdout, directory):
    keys = [
        ("feature_ablation", "FA0"),
        ("feature_ablation", "FA5"),
        ("sensitivity", "S04"),
        ("optimization", "OPTUNA_BEST"),
    ]

    data = holdout.set_index(
        ["study", "experiment_id"]
    ).loc[keys]

    comparison_bars(
        data,
        [
            "Baseline\nFA0",
            "Full Behavioral\nFA5",
            "Best OFAT\nS04",
            "Optuna Best",
        ],
        "LightGBM Study: Tuning vs. Development Holdout",
        directory,
        "05_model_comparison.png",
    )


def read_verified_csv(path, expected_hash):
    """Check the exact CSV bytes, allowing only a uniform Git newline conversion."""
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_hash:
        lf = raw.replace(b"\r\n", b"\n")
        crlf = lf.replace(b"\n", b"\r\n")
        if b"\r" in lf or raw not in (lf, crlf):
            raise ValueError(f"Mixed or invalid line endings: {path}")
        alternate = crlf if raw == lf else lf
        if hashlib.sha256(alternate).hexdigest() != expected_hash:
            raise ValueError(f"CSV checksum mismatch: {path}")
    return pd.read_csv(BytesIO(raw)), actual


def load_inputs():
    """Use the archived aggregate data only. Do not load models or transactions."""
    sources = {
        "holdout": (HOLDOUT_DIR, "holdout_results.csv", "metrics_sha256"),
        "sensitivity": (SENSITIVITY_DIR, "sensitivity.csv", "metrics_sha256"),
        "trials": (OPTUNA_DIR, "trials.csv", "trials_sha256"),
        "comparison": (OPTUNA_DIR, "comparison.csv", "comparison_sha256"),
    }
    frames, hashes = {}, {}
    for name, (directory, filename, key) in sources.items():
        meta = json.loads((directory / "run_metadata.json").read_text(encoding="utf-8"))
        if meta["status"] != "completed" or meta["test_used"] is not False:
            raise ValueError(f"Invalid run metadata: {directory}")
        path = directory / filename
        frame, actual = read_verified_csv(path, meta[key])
        frames[name] = frame
        hashes[path.relative_to(BASE).as_posix()] = {
            "file_sha256": actual,
            "recorded_sha256": meta[key],
        }

    holdout = frames["holdout"]
    if len(holdout) != 34 or holdout.duplicated(["study", "experiment_id"]).any():
        raise ValueError("Expected 34 distinct holdout study/experiment pairs.")
    comparison = frames["comparison"]
    reference_ap = comparison.loc[
        comparison["experiment_id"] == "FA5", "average_precision"
    ].item()
    recorded = holdout.loc[
        (holdout["study"] == "optimization") & (holdout["experiment_id"] == "FA5"),
        "tuning_ap",
    ].item()
    if not np.isclose(reference_ap, recorded, atol=1e-12, rtol=0):
        raise ValueError("FA5 tuning AP differs across results.")
    return frames, reference_ap, hashes


def plot_confusion(holdout, directory):
    """Show counts and within-class proportions at each frozen threshold."""
    rows = holdout.loc[holdout["study"] == "optimization"].set_index("experiment_id")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, key, label in zip(axes, ["FA5", "OPTUNA_BEST"], ["FA5", "Optuna Best"]):
        row = rows.loc[key]
        counts = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        rates = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks([0, 1], ["No alert", "Alert"])
        ax.set_yticks([0, 1], ["Legitimate", "Fraud"])
        ax.set_ylabel("Actual class")
        ax.set_title(f"{label}   |   threshold {row.threshold:.6f}")
        for (i, j), count in np.ndenumerate(counts):
            ax.text(j, i, f"{count:,}\n{rates[i, j]:.2%}", ha="center", va="center",
                    fontsize=13, color="white" if rates[i, j] > 0.5 else "#122344")
    fig.suptitle("Development holdout: counts and percentages within each row",
                 fontweight="bold")
    save_figure(fig, directory, "06_confusion_matrices.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify CSVs without plotting.")
    args = parser.parse_args()
    frames, reference_ap, hashes = load_inputs()
    print(f"Verified {len(hashes)} CSVs. FA5 tuning AP = {reference_ap:.9f}")
    if args.check_only:
        return

    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

    holdout = frames["holdout"]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as temp:
        stage = Path(temp)
        plot_feature_ablation(holdout, stage)
        plot_sensitivity(holdout, frames["sensitivity"], stage)
        plot_optuna(frames["trials"], reference_ap, stage)
        plot_temporal_window(holdout, stage)
        plot_summary(holdout, stage)
        plot_confusion(holdout, stage)

        manifest = {
            "study_id": STUDY_ID,
            "source_metrics_sha256": hashes[
                (HOLDOUT_DIR / "holdout_results.csv").relative_to(BASE).as_posix()
            ]["file_sha256"],
            "sources": hashes,
            "test_used": False,
            "figures": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(stage.glob("*.png"))
            },
        }
        (stage / "figure_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        stage.rename(OUTPUT)
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
