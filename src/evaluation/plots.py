"""Figures for the evaluation report (owner: Khoa)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402


# Fixed categorical order: a run keeps its colour across every figure.
SERIES_COLORS = [
    "#257de0", "#f47230", "#00b894", "#f2a600",
    "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
]
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
SEQ_BLUE = ["#eaf2fc", "#257de0"]  # light -> dark, one hue


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def plot_pr_curves(runs, out_path, title="Precision–Recall (validation)"):
    """Draw one PR curve per run.

    ``runs`` is a list of dicts with keys: label, y, score, and optionally
    ``point`` = (recall, precision) for the chosen operating threshold.
    """
    if not runs:
        raise ValueError("No runs to plot.")
    if len(runs) > len(SERIES_COLORS):
        raise ValueError("Too many runs for one figure; split into panels.")

    fig, ax = plt.subplots(figsize=(7, 5.6), dpi=150)
    fraud_rate = float(np.mean(runs[0]["y"]))

    for i, run in enumerate(runs):
        color = SERIES_COLORS[i]
        precision, recall, _ = precision_recall_curve(run["y"], run["score"])
        # sklearn appends (recall=0, precision=1) by convention; it is not a real threshold.
        precision, recall = precision[:-1], recall[:-1]
        ax.step(recall, precision, where="post", color=color, linewidth=2, label=run["label"])
        if run.get("point") is not None:
            r, p = run["point"]
            ax.plot(r, p, "o", markersize=8, color=color,
                    markeredgecolor="white", markeredgewidth=2)

    ax.axhline(fraud_rate, color=TEXT_MUTED, linestyle="--", linewidth=1)
    ax.text(0.01, fraud_rate + 0.01, f"đoán ngẫu nhiên (AP ≈ {fraud_rate:.4f})",
            ha="left", va="bottom", fontsize=8, color=TEXT_MUTED)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=2 if len(runs) > 3 else len(runs))
    ax.text(1.0, -0.30, "● ngưỡng đã chọn trên validation", transform=ax.transAxes,
            ha="right", fontsize=8, color=TEXT_MUTED)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return Path(out_path)


def plot_pr_panels(panels, out_path, colors=None, title="Precision–Recall (validation)"):
    """Several PR panels side by side, sharing axes.

    ``panels`` is a list of (panel_title, runs); runs as in ``plot_pr_curves``.
    ``colors`` maps run label key -> colour so a run keeps its colour in every
    panel; key is run["key"] (falls back to label).
    """
    panels = [(name, runs) for name, runs in panels if runs]
    if not panels:
        raise ValueError("No runs to plot.")

    keys = []
    for _, runs in panels:
        for run in runs:
            key = run.get("key", run["label"])
            if key not in keys:
                keys.append(key)
    if colors is None:
        if len(keys) > len(SERIES_COLORS):
            raise ValueError("Too many runs; split into more figures.")
        colors = {key: SERIES_COLORS[i] for i, key in enumerate(keys)}

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 5.4), dpi=150,
                             sharey=True, squeeze=False)
    for ax, (panel_title, runs) in zip(axes[0], panels):
        fraud_rate = float(np.mean(runs[0]["y"]))
        for run in runs:
            color = colors[run.get("key", run["label"])]
            precision, recall, _ = precision_recall_curve(run["y"], run["score"])
            precision, recall = precision[:-1], recall[:-1]
            ax.step(recall, precision, where="post", color=color, linewidth=2, label=run["label"])
            if run.get("point") is not None:
                r, p = run["point"]
                ax.plot(r, p, "o", markersize=8, color=color,
                        markeredgecolor="white", markeredgewidth=2)
        ax.axhline(fraud_rate, color=TEXT_MUTED, linestyle="--", linewidth=1)
        ax.text(0.01, fraud_rate + 0.01, f"đoán ngẫu nhiên (AP ≈ {fraud_rate:.4f})",
                ha="left", va="bottom", fontsize=8, color=TEXT_MUTED)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall")
        ax.set_title(panel_title, color=TEXT, fontsize=10, loc="left")
        _style(ax)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13),
                  ncol=2)
    axes[0][0].set_ylabel("Precision")
    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.text(0.99, 0.01, "● ngưỡng đã chọn trên validation", ha="right", fontsize=8,
             color=TEXT_MUTED)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return Path(out_path)


def plot_confusion_matrices(rows, out_path, title="Confusion matrix tại ngưỡng đã chọn"):
    """One small panel per run; colour = row-normalised rate, text = count."""
    if not rows:
        raise ValueError("No rows to plot.")

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    n = len(rows)
    cols = 2 if n == 4 else min(n, 3)
    nrows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(3.2 * cols, 3.0 * nrows), dpi=150,
                             squeeze=False)

    for ax, row in zip(axes.flat, rows):
        counts = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        rates = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
        for (i, j), c in np.ndenumerate(counts):
            ink = "white" if rates[i, j] > 0.55 else TEXT
            ax.text(j, i, f"{c:,}\n({rates[i, j]:.1%})", ha="center", va="center",
                    fontsize=8, color=ink)
        ax.set_xticks([0, 1], ["Bình thường", "Gian lận"], fontsize=8)
        ax.set_yticks([0, 1], ["Bình thường", "Gian lận"], fontsize=8)
        ax.set_xlabel("Dự đoán", fontsize=8, color=TEXT_MUTED)
        ax.set_ylabel("Thực tế", fontsize=8, color=TEXT_MUTED)
        ax.set_title(f"{row['run_id']}\nt = {row['threshold']:.4f}", fontsize=9, color=TEXT)
        for spine in ax.spines.values():
            spine.set_visible(False)

    for ax in list(axes.flat)[n:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return Path(out_path)