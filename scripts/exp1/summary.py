"""One-page summary of experiment 1 from the analyze.py folders (run analyze.py first).

    python scripts/exp1/summary.py --split val
Prints, with macro-F1 (cal_grey; text-only rows use the generated answer):
  E1  every method x K on ctx25, the difference to uniform with its 95% CI and Holm p
  E2  per sample design (10 s clips, whole phase ctx0, whole phase + context ctx25):
      uniform, every method minus uniform (the same methods in every design, chosen in
      advance), and the share of frames that match uniform
  E3  with and without the position hint (H5)
  E4  the same frames as images and as one video; 16 frames
Differences in E3/E4 are point estimates; their CIs vs uniform are in main_table.csv.
"""
import argparse
import glob
import os

import pandas as pd

DESIGNS = [("10 s clips", "len10"), ("whole phase (ctx0)", "lenphase_rel4_ctx0"),
           ("whole phase + 25% context (ctx25)", "lenphase_rel4_ctx25")]
E2_METHODS = ["sharpness_uniform", "hist_coverage", "hist_diff", "motion_max", "motion_min",
              "oracle"]


def table(results_dir, split, design, pred):
    pattern = os.path.join(results_dir, "analysis", f"{split}_{design}*_{pred}", "main_table.csv")
    paths = [p for p in glob.glob(pattern)
             if design != "len10" or "_rel4" in os.path.basename(os.path.dirname(p))]
    return pd.read_csv(paths[0]) if paths else None


def f1(t, sel, k):
    r = t[(t.selector == sel) & (t.k == k)]
    return float(r.macro_f1.iloc[0]) if len(r) else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="val")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--pred", default="cal_grey")
    a = p.parse_args()
    fmt = lambda x: f"{x:.3f}"
    t25 = table(a.results_dir, a.split, "lenphase_rel4_ctx25", a.pred)
    if t25 is None:
        raise SystemExit("no ctx25 analysis found; run analyze.py first")
    base = t25[~t25.selector.str.contains(r"\+") & ~t25.selector.str.startswith("random_s")
               & (t25.k <= 6)]
    cols = [c for c in ("selector", "k", "macro_f1", "f1_lo", "f1_hi", "d_f1", "d_f1_lo",
                        "d_f1_hi", "mcnemar_p_holm", "same_as_uniform", "any_correct")
            if c in base]
    print(f"E1  methods x K, whole phase + 25% context, {a.split}, macro-F1 ({a.pred})")
    print(base[cols].to_string(index=False, float_format=fmt))
    rnd = t25[t25.selector.str.startswith("random_s")].groupby("k").macro_f1.agg(["min", "max"])
    if len(rnd):
        print("random seeds (chance band): " + ", ".join(
            f"K={k}: {r['min']:.3f}-{r['max']:.3f}" for k, r in rnd.iterrows()))

    print(f"\nE2  sample design: macro-F1 of uniform, and every method minus uniform")
    rows = []
    for name, design in DESIGNS:
        t = table(a.results_dir, a.split, design, a.pred)
        if t is None:
            continue
        for k in (2, 4):
            row = {"design": name, "k": k, "text_only": f1(t, "text_only", 0),
                   "uniform": f1(t, "uniform", k)}
            for sel in E2_METHODS:
                row[sel] = f1(t, sel, k) - row["uniform"]
            same = t[(t.k == k) & t.selector.isin(E2_METHODS[:-1])].same_as_uniform
            row["same_as_uniform"] = float(same.mean()) if len(same) else float("nan")
            rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False, float_format=fmt) if rows else "  (not run)")

    print(f"\nE3  position hint (H5): macro-F1 without -> with")
    for sel, ks in (("text_only", [0]), ("uniform", [2, 4, 6]), ("motion_min", [2, 4, 6])):
        for k in ks:
            a0, a1 = f1(t25, sel, k), f1(t25, sel + "+pos", k)
            print(f"  {sel:<11} K={k}: {a0:.3f} -> {a1:.3f}  ({a1 - a0:+.3f})")

    print(f"\nE4  uniform frames as images -> as one video with timestamps")
    for k in (2, 4, 6, 16):
        a0, a1 = f1(t25, "uniform", k), f1(t25, "uniform+video", k)
        print(f"  K={k:<2}: {a0:.3f} -> {a1:.3f}  ({a1 - a0:+.3f})")


if __name__ == "__main__":
    main()
