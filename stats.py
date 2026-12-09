"""[2] Phase duration statistics from segments.csv.

    python stats.py
Outputs: {meta_dir}/phase_stats.csv and {meta_dir}/phase_durations.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import parse_args

THRESHOLDS = (10, 30, 60)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta_dir", default="meta")
    args = parse_args(p)

    seg = pd.read_csv(os.path.join(args.meta_dir, "segments.csv"))
    rows = []
    for (pid, name), g in seg.groupby(["phase_id", "phase_name"], sort=True):
        d = g["duration_sec"]
        row = {"phase_id": pid, "phase_name": name, "n_segments": len(d),
               "n_videos": g["video_id"].nunique(),
               "min_sec": d.min(), "median_sec": d.median(),
               "mean_sec": d.mean(), "max_sec": d.max()}
        for t in THRESHOLDS:
            row[f"n_ge_{t}s"] = int((d >= t).sum())
            # how many non-overlapping clips of length t exist in total
            row[f"n_clips_{t}s"] = int((d // t).sum())
        rows.append(row)
    stats = pd.DataFrame(rows)
    out_csv = os.path.join(args.meta_dir, "phase_stats.csv")
    stats.to_csv(out_csv, index=False, float_format="%.1f")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(stats.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"\nsaved {out_csv}")

    fig, ax = plt.subplots(figsize=(11, 5))
    groups = [seg.loc[seg.phase_id == pid, "duration_sec"] for pid in stats.phase_id]
    ax.boxplot(groups, showfliers=True)
    ax.set_xticks(range(1, len(stats) + 1))
    ax.set_xticklabels([f"{i}. {n}" for i, n in zip(stats.phase_id, stats.phase_name)],
                       rotation=35, ha="right", fontsize=8)
    ax.set_yscale("log")
    for t in THRESHOLDS:
        ax.axhline(t, ls="--", lw=0.8, color="gray")
    ax.set_ylabel("segment duration (s, log scale)")
    ax.set_title("Cataract-101: duration of contiguous phase segments")
    fig.tight_layout()
    out_png = os.path.join(args.meta_dir, "phase_durations.png")
    fig.savefig(out_png, dpi=150)
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()
