"""Plot the post-processing results."""
import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
RAW, ORDER, CALIB, BOTH, FIX = "#8a8a8a", "#f47230", "#00b894", "#84b9f3", "#1757ac"
VARIANTS = [("raw", "Raw (argmax)", RAW), ("order", "Order only", ORDER),
            ("calib", "Calibration only", CALIB), ("calib+order", "Calibration + order", BOTH),
            ("calib+order+dur/F1", "+ lens fixes (duration split, F1 fit)", FIX)]
MAIN = [VARIANTS[0], VARIANTS[3], VARIANTS[4]]
CLASSES = ["Rhexis", "Phaco", "Irrigation/\naspiration", "Lens\nimplantation"]
DENSE = "B_dense_Qwen3-VL-8B-Instruct"
METHODS = {"uniform": "uniform", "hist_coverage": "histogram coverage",
           "sharpness_uniform": "sharpness + uniform", "color": "colour change",
           "motion": "motion", "dinov2_coverage": "DINOv2 coverage", "blip_topk": "BLIP top-k",
           "focus_blip": "FOCUS (BLIP)", "oracle": "oracle (uses labels)"}
TEXTWIDTH = 16.6 / 2.54

plt.rcParams.update({"font.size": 8, "font.family": "serif",
                     "font.serif": ["Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42,
                     "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False})


def label(r):
    if r.method.startswith("dense"):
        return "every second (60/min)"
    m = re.sub(r"_a0\.\d+|_hf", "", r.method)
    return f"{r.frames_per_min:g}/min · {METHODS.get(m, m)}"


def save(fig, out):
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig1(df, out):
    df = df[df.scheme == "B"]
    w = df.pivot_table(index="setting", columns="variant", values=["acc_video_mean", "macro_f1"])
    first = df.drop_duplicates("setting").set_index("setting")
    rows = w.index.to_series().map(lambda n: label(first.loc[n]))
    order = w[("acc_video_mean", "calib+order+dur/F1")].sort_values().index
    y = range(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 0.15 * len(order) + 0.9), sharey=True)
    for ax, metric, title, xlim in [
            (axes[0], "acc_video_mean", "Accuracy (mean over test videos)", (0.38, 0.80)),
            (axes[1], "macro_f1", "Macro-F1 over the four phases", (0.15, 0.75))]:
        vals = {v: w[(metric, v)].loc[order].to_numpy() for v, _, _ in MAIN}
        lo = vals["raw"]
        hi = [max(a, b) for a, b in zip(vals["calib+order"], vals["calib+order+dur/F1"])]
        ax.hlines(y, lo, hi, color=GRID, lw=1.5, zorder=1)
        for v, name, color in MAIN:
            ax.scatter(vals[v], y, s=18, color=color, zorder=3, label=name,
                       edgecolor="white", linewidth=0.6)
        for i, x in enumerate(vals["calib+order+dur/F1"]):
            ax.text(max(hi[i], x) + 0.008, i, f"{x:.2f}", va="center", fontsize=6,
                    color=TEXT2)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.set_xlabel(title)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    labels = rows.loc[order].tolist()
    axes[0].set_yticks(list(y), labels, fontsize=6.5)
    for t in axes[0].get_yticklabels():
        if t.get_text().startswith("every"):
            t.set_fontweight("bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=1.0)
    save(fig, out)


def fig2(df, out):
    picks = [(DENSE, "Every second\n(60/min)")]
    picks += [(f"Bsel_uniform_N{n}", f"Uniform\n{n}/min") for n in (12, 6, 2)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.7),
                               gridspec_kw={"width_ratios": [1.25, 1]})

    width, gap = 0.16, 0.012
    for j, (v, name, color) in enumerate(VARIANTS):
        vals = [df[(df.setting == s) & (df.variant == v)].acc_video_mean.iloc[0]
                for s, _ in picks]
        xs = [i + (j - 2) * width for i in range(len(picks))]
        a.bar(xs, vals, width - gap, color=color, label=name, zorder=2)
        if v in ("raw", "calib+order+dur/F1"):
            for x, val in zip(xs, vals):
                a.text(x, val + 0.01, f"{val:.2f}", ha="center", fontsize=5.5, color=TEXT2)
    a.set_xticks(range(len(picks)), [p[1] for p in picks])
    a.set_ylim(0, 0.85)
    a.set_ylabel("Accuracy (mean over videos)")
    a.yaxis.grid(True, color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.tick_params(axis="x", length=0)
    a.set_title("(a) Accuracy after each post-processing step", loc="left", fontsize=8)

    d = df[df.setting == DENSE].set_index("variant")
    cols = [f"recall_{c}" for c in (1, 2, 3, 4)]
    width = 0.27
    for j, (v, name, color) in enumerate(MAIN):
        vals = d.loc[v, cols].astype(float).tolist()
        xs = [i + (j - 1) * width for i in range(4)]
        b.bar(xs, vals, width - 0.02, color=color, zorder=2)
        for x, val in zip(xs, vals):
            b.text(x, val + 0.015, f"{val:.2f}", ha="center", fontsize=5.5, color=TEXT2)
    b.set_xticks(range(4), CLASSES)
    b.set_ylim(0, 1.1)
    b.set_ylabel("Recall")
    b.yaxis.grid(True, color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.tick_params(axis="x", length=0)
    b.set_title("(b) Recall per phase, every second", loc="left", fontsize=8)

    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
               fontsize=7, columnspacing=1.2, handlelength=1.2)
    fig.tight_layout(w_pad=1.5)
    save(fig, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--timeline_dir", default="results_timeline")
    args = p.parse_args()
    ev = os.path.join(args.timeline_dir, args.split, "eval")
    df = pd.read_csv(os.path.join(ev, "postprocess.csv"))
    figs = os.path.join(ev, "figs")
    os.makedirs(figs, exist_ok=True)
    fig1(df, os.path.join(figs, "fig1_gain_all_settings"))
    fig2(df, os.path.join(figs, "fig2_ablation"))
    print(f"saved {figs}/fig1_gain_all_settings.{{pdf,png}}, fig2_ablation.{{pdf,png}}")


if __name__ == "__main__":
    main()
