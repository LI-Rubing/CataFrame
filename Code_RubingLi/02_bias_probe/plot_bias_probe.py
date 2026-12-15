"""Plot the bias probe results."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = ["Rhexis", "Phaco", "I/A", "Lens"]
COLORS = ["#6488A8", "#C39B52", "#699B88", "#A97A99"]  # PhaseOne..PhaseFour of the paper
ORDERS = {"orig": [0, 1, 2, 3], "rot1": [1, 2, 3, 0], "rot2": [2, 3, 0, 1],
          "rot3": [3, 0, 1, 2], "rev": [3, 2, 1, 0]}
TEXTWIDTH = 16.6 / 2.54

plt.rcParams.update({"font.size": 8, "font.family": "serif",
                     "font.serif": ["Liberation Serif", "DejaVu Serif"], "pdf.fonttype": 42,
                     "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False})


def row_label(order, name):
    opts = "  ".join(f"{i + 1} {NAMES[c]}" for i, c in enumerate(order))
    return f"{'original' if name == 'orig' else name}:  {opts}"


def stacked(ax, d, title):
    rows = list(ORDERS)
    for i, o in enumerate(rows):
        p = np.array(d[d.order == o].probs_by_class.tolist()).mean(0)
        left = 0.0
        for c in range(4):
            ax.barh(i, p[c], left=left, color=COLORS[c], height=0.7,
                    edgecolor="white", linewidth=0.6)
            if p[c] >= 0.2:
                ax.text(left + p[c] / 2, i, f"{p[c]:.2f}", ha="center", va="center",
                        fontsize=6.5, color="white")
            left += p[c]
    ax.set_xlim(0, 1)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks([0, 0.5, 1])
    ax.set_title(title, loc="left", fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def main():
    base = "results_timeline/bias_probe"
    d = pd.DataFrame([json.loads(line) for line in open(os.path.join(base, "probe.jsonl"))])
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 2.3), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    stacked(axes[0], d[d.kind == "noimage"], "(a) No image")
    stacked(axes[1], d[d.kind == "blank"], "(b) Blank / noise images")
    stacked(axes[2], d[d.kind == "real"], "(c) Real frames")
    axes[0].set_yticks(range(len(ORDERS)), [row_label(v, k) for k, v in ORDERS.items()])
    for ax in axes[:3]:
        ax.set_xlabel("Mean probability")

    ax = axes[3]
    real = d[d.kind == "real"]
    for i, o in enumerate(ORDERS):
        m = real[real.order == o]
        P, y = np.array(m.probs_by_class.tolist()), m.label.to_numpy()
        for c in range(4):
            ax.scatter(roc_auc_score(y == c + 1, P[:, c]), i + (c - 1.5) * 0.14, s=20, color=COLORS[c],
                       edgecolor="white", linewidth=0.5, zorder=3)
    ax.axvline(0.5, color=TEXT2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(0.505, len(ORDERS) - 0.55, "chance", fontsize=6, color=TEXT2, va="bottom")
    ax.set_xlim(0.45, 0.9)
    ax.set_xlabel("AUC per phase")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("(d) AUC, real frames", loc="left", fontsize=8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    fig.legend(handles, NAMES, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=1.5)
    fig.tight_layout(w_pad=1.6)
    os.makedirs(os.path.join(base, "figs"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(base, "figs", f"fig_bias_probe.{ext}"), dpi=200,
                    bbox_inches="tight", pad_inches=0.02)
    print(f"saved {base}/figs/fig_bias_probe.{{pdf,png}}")


if __name__ == "__main__":
    main()
