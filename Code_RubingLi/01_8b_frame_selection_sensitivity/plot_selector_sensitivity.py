"""Plot accuracy gain over uniform for each selector (appendix C)."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEL, ORACLE = "#1757ac", "#c0392b"
TEXTWIDTH = 16.6 / 2.54
ROWS = [("oracle_a0.25", r"Oracle, $\alpha$=0.25"), ("oracle_a0.5", r"Oracle, $\alpha$=0.5"),
        ("oracle_a0.75", r"Oracle, $\alpha$=0.75"), ("dinov2_coverage", "DINOv2 coverage"),
        ("hist_coverage", "Histogram coverage"), ("sharpness_uniform", "Sharpness + uniform"),
        ("motion_a0.5", r"Motion, $\alpha$=0.5"), ("color_a0.5", r"Colour change, $\alpha$=0.5"),
        ("blip_topk_hf", "BLIP top-$k$"), ("focus_blip_hf", "FOCUS (BLIP)")]

plt.rcParams.update({"font.size": 8, "font.family": "serif",
                     "font.serif": ["Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42,
                     "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--timeline_dir", default="results_timeline")
    args = ap.parse_args()
    eval_dir = os.path.join(args.timeline_dir, args.split, "eval")
    s = pd.read_csv(os.path.join(eval_dir, "summary.csv"))
    s = s[s.scheme == "B"]

    budgets = [12.0, 6.0, 2.0]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.3), sharey=True)
    for ax, fpm in zip(axes, budgets):
        b = s[s.frames_per_min == fpm].set_index("method")
        for y, (m, _) in enumerate(ROWS):
            r = b.loc[m]
            d, lo, hi = 100 * r.diff_vs_uniform, 100 * r.ci_low, 100 * r.ci_high
            c = ORACLE if m.startswith("oracle") else SEL
            sig = lo > 0 or hi < 0
            ax.plot([lo, hi], [y, y], color=c, lw=1.1, solid_capstyle="butt")
            ax.plot(d, y, "o", ms=3.6, color=c, mfc=c if sig else "white", mew=1.0, zorder=3)
        ax.axvline(0, color=TEXT2, lw=0.7, ls="--", zorder=0)
        ax.set_xlim(-2.5, 2.5)
        ax.set_title(f"{fpm:g} frames/min", fontsize=8, color=TEXT)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(ROWS)), [n for _, n in ROWS])
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Accuracy difference to Uniform (points), 95% paired bootstrap interval")
    os.makedirs(os.path.join(eval_dir, "figs"), exist_ok=True)
    out = os.path.join(eval_dir, "figs", "fig_selector_sensitivity")
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", out)

    # full table for the appendix
    t = s[s.method != "uniform"].copy()
    t = t[t.frames_per_min.isin(budgets)]
    for fpm in budgets:
        u = s[(s.method == "uniform") & (s.frames_per_min == fpm)].iloc[0]
        print(f"\n{fpm:g}/min uniform: acc {100*u.acc_video_mean:.1f} edit {u.edit:.1f} "
              f"f1@25 {u['f1@25']:.1f}")
        for _, r in t[t.frames_per_min == fpm].sort_values("method").iterrows():
            print(f"  {r.method:20s} n={r.n_videos} acc {100*r.acc_video_mean:.1f} "
                  f"d {100*r.diff_vs_uniform:+.1f} [{100*r.ci_low:+.1f}, {100*r.ci_high:+.1f}] "
                  f"edit {r.edit:.1f} f1@25 {r['f1@25']:.1f}")
    d = s[s.method.str.startswith("dense")].iloc[0]
    print(f"\ndense: acc {100*d.acc_video_mean:.1f} edit {d.edit:.1f} f1@25 {d['f1@25']:.1f}")


if __name__ == "__main__":
    main()
