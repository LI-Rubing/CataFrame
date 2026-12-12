"""Compare frame selectors with uncertainty: the main table and figures of experiment 1.

    python analyze.py --split test --label_set rel4 --list_tag n100 --clip_len 10
    python analyze.py --split test --label_set rel4 --clip_len 0          # whole phases
Reads results/{split}/*.jsonl of ONE setting (split, label set, clip list, clip length, model)
and writes results/analysis/{name}/:

  main_table.csv   per selector and K: accuracy and macro-F1 with 95% CIs, the difference to
                   `uniform` at the same K with its CI, exact McNemar p (raw and Holm-adjusted
                   over the primary comparisons), share of frames also picked by uniform,
                   median selection time, mean log-probability of the true class
  metric_vs_k.png  metric per K; random seeds as a grey band, text-only as a dotted line
  metric_vs_cost.png  metric at --k_plot against median selection time
  per_class_f1.png    F1 per selector and class at --k_plot
  length_table.csv    whole phases only: accuracy on the shorter and the longer half of each
                      class (split at the class median length), to see if selection helps more
                      when there is more to choose from

Uncertainty: clips of one video are not independent, so CIs come from a cluster bootstrap over
VIDEOS (Efron & Tibshirani, 1993); the same resamples give the paired CI of "method - uniform".
McNemar (exact binomial on the clips where exactly one of the two is right) is the classical
paired test (McNemar, 1947; Dietterich, 1998); it treats clips as independent, so read it
together with the bootstrap CI. Holm (1979) adjusts the p-values of the primary comparisons:
every selector vs uniform at every K, except uniform_ends, the random seeds and the oracle.
Input variants (run.py --position_hint / --as_video, named e.g. uniform+pos, uniform+video) are
reference rows: compared with plain uniform at the same K, never in the Holm family, not in
metric_vs_k.png. For the oracle, any_correct is the share of clips where at least one scored
frame alone is classified correctly.

--pred chooses which prediction is scored: gen (the generated answer), prob (most probable
option), cal_grey (default, bias-corrected with grey images; the plan's main result) or
cal_mean (see evaluate.py). Files without that prediction fall back to gen, with a warning.
"""
import argparse
import glob
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import clips_path, is_whole_phase, len_tag, list_suffix, parse_args
from evaluate import has_probs, load, mean_priors, probability_versions, setting
from label_sets import class_ids, class_names

NOT_PRIMARY = ("uniform", "uniform_ends", "oracle", "text_only")


def is_random(name: str) -> bool:
    return name.startswith("random_s")


def is_variant(name: str) -> bool:
    """Another input of the same frames (uniform+pos, uniform+video): a reference row."""
    return "+" in name


def order_key(name: str):
    rank = {"text_only": 0, "uniform": 1, "uniform_ends": 2}.get(name, 3)
    return (rank + (1 if is_random(name) else 0) + (2 if name == "oracle" else 0)
            + (4 if is_variant(name) else 0), name)


def predictions(df, kind, priors):
    """(predicted class ids, mean log-prob of the true class or nan, kind actually used)."""
    if kind == "gen" or not has_probs(df):
        return df["pred"].to_numpy(), np.nan, "gen"
    versions = probability_versions(df, priors.get(setting(df)))
    if kind not in versions:
        return df["pred"].to_numpy(), np.nan, "gen"
    p = versions[kind]
    ids = class_ids(df["label_set"].iloc[0])
    true = np.searchsorted(ids, df["y"].to_numpy())
    logp = float(np.log(np.maximum(p[np.arange(len(p)), true], 1e-12)).mean())
    return np.array(ids)[p.argmax(axis=1)], logp, kind


def video_weights(video_ids, n_boot, seed):
    """(n_boot x n_clips) weights: how often each clip's video was drawn in each resample."""
    videos, inverse = np.unique(video_ids, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(videos), size=(n_boot, len(videos)))
    counts = np.zeros((n_boot, len(videos)))
    np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1)
    return counts[:, inverse]


def accuracy(w, correct):
    return (w @ correct) / w.sum(axis=-1)


def macro_f1(w, y, pred, ids):
    f1 = []
    for c in ids:
        tp = w @ ((y == c) & (pred == c))
        fp = w @ ((y != c) & (pred == c))
        fn = w @ ((y == c) & (pred != c))
        den = 2 * tp + fp + fn
        f1.append(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0))
    return np.mean(f1, axis=0)


def mcnemar_exact(a_right, b_right) -> float:
    b = int(np.sum(a_right & ~b_right))
    c = int(np.sum(~a_right & b_right))
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(np.where(ok, p, np.inf))[:ok.sum()]
    m, running = len(idx), 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def load_setting(args):
    files = sorted(glob.glob(os.path.join(args.results_dir, "*", "*.jsonl")))
    dfs = {path: load(path) for path in files}
    priors = mean_priors(dfs, args.meta_dir)
    want = os.path.join(args.results_dir, args.split) + os.sep
    chosen = {}
    for path, df in dfs.items():
        if not path.startswith(want) or df.empty:
            continue
        first = df.iloc[0]
        if (first["label_set"] != args.label_set or first["list_tag"] != args.list_tag
                or float(first["clip_len_sec"]) != float(args.clip_len)):
            continue
        if args.only_model and args.only_model not in first["model"]:
            continue
        chosen[path] = df
    if not chosen:
        raise SystemExit("no result files for this setting; check --split/--label_set/"
                         "--list_tag/--clip_len/--only_model")
    models = {(df["model"].iloc[0], df["quant"].iloc[0]) for df in chosen.values()}
    if len(models) > 1:
        raise SystemExit(f"several models in these results {sorted(models)}; pick one with "
                         f"--only_model")
    return chosen, priors


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--label_set", default="rel4")
    p.add_argument("--list_tag", default="")
    p.add_argument("--clip_len", type=float, default=10, help="0 = whole phase segments")
    p.add_argument("--only_model", default=None,
                   help="substring of the model name, if the results hold several models")
    p.add_argument("--pred", default="cal_grey", choices=["gen", "prob", "cal_grey", "cal_mean"])
    p.add_argument("--metric", default="macro_f1", choices=["macro_f1", "accuracy"],
                   help="metric of the figures (the table has both)")
    p.add_argument("--k_plot", type=int, default=4)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--meta_dir", default="meta")
    args = parse_args(p)

    chosen, priors = load_setting(args)
    ids, names = class_ids(args.label_set), class_names(args.label_set)

    # one entry per (selector, k); align every file on the clips they all have
    runs = {}
    for path, df in chosen.items():
        first = df.iloc[0]
        runs[(first["selector"], int(first["k"]))] = df.set_index("clip_id")
    common = sorted(set.intersection(*(set(d.index) for d in runs.values())))
    sizes = {key: len(d) for key, d in runs.items()}
    if len(set(sizes.values())) > 1:
        print(f"NOTE: files cover {min(sizes.values())}-{max(sizes.values())} clips; "
              f"using the {len(common)} clips they all have")
    if not common:
        raise SystemExit("the result files have no clip in common")
    ref = next(iter(runs.values())).loc[common]
    y = ref["y"].to_numpy()
    W = video_weights(ref["video_id"].to_numpy(), args.n_boot, args.seed)
    ones = np.ones(len(common))

    preds, rows, fallback = {}, [], set()
    for (sel, k), d in sorted(runs.items(), key=lambda kv: (order_key(kv[0][0]), kv[0][1])):
        d = d.loc[common].reset_index()
        pred, logp, used = predictions(d, args.pred, priors)
        if used != args.pred:
            fallback.add(f"{sel} k={k}")
        preds[sel, k] = pred
        right = (pred == y).astype(float)
        acc_b, f1_b = accuracy(W, right), macro_f1(W, y, pred, ids)
        row = {"selector": sel, "k": k, "pred": used, "n_clips": len(common),
               "accuracy": accuracy(ones, right),
               "acc_lo": ci(acc_b)[0], "acc_hi": ci(acc_b)[1],
               "macro_f1": float(macro_f1(ones, y, pred, ids)),
               "f1_lo": ci(f1_b)[0], "f1_hi": ci(f1_b)[1],
               "mean_logp": logp,
               "select_ms_median": (float(d["select_sec"].median()) * 1000
                                    if "select_sec" in d and d["select_sec"].notna().any()
                                    else np.nan)}
        if (("uniform", k) in runs and sel not in ("uniform", "text_only")):
            u = preds.get(("uniform", k))
            if u is None:  # uniform sorts first, so this only happens without uniform
                u = predictions(runs["uniform", k].loc[common].reset_index(), args.pred,
                                priors)[0]
            u_right = (u == y).astype(float)
            d_acc = acc_b - accuracy(W, u_right)
            d_f1 = f1_b - macro_f1(W, y, u, ids)
            row.update({
                "d_acc": row["accuracy"] - accuracy(ones, u_right),
                "d_acc_lo": ci(d_acc)[0], "d_acc_hi": ci(d_acc)[1],
                "d_f1": row["macro_f1"] - float(macro_f1(ones, y, u, ids)),
                "d_f1_lo": ci(d_f1)[0], "d_f1_hi": ci(d_f1)[1],
                "mcnemar_p": mcnemar_exact(right.astype(bool), u_right.astype(bool))})
            usel = runs["uniform", k].loc[common, "selected_indices"]
            msel = runs[sel, k].loc[common, "selected_indices"]
            row["same_as_uniform"] = float(np.mean(
                [len(set(a) & set(b)) / max(len(a), 1) for a, b in zip(msel, usel)]))
        if "select_details" in d and d["select_details"].notna().any():
            row["any_correct"] = float(np.mean([bool(x and x.get("any_correct"))
                                                for x in d["select_details"]]))
        rows.append(row)
    table = pd.DataFrame(rows)
    primary = (~table.selector.isin(NOT_PRIMARY) & ~table.selector.map(is_random)
               & ~table.selector.map(is_variant)
               & table.get("mcnemar_p", pd.Series(np.nan, index=table.index)).notna())
    table["primary"] = primary
    table["mcnemar_p_holm"] = np.nan
    if primary.any():
        table.loc[primary, "mcnemar_p_holm"] = holm(table.loc[primary, "mcnemar_p"])

    name = (f"{args.split}_len{len_tag(args.clip_len)}{list_suffix(args.label_set, args.list_tag)}"
            f"_{ref['model'].iloc[0].split('/')[-1]}_{args.pred}")
    out = os.path.join(args.results_dir, "analysis", name)
    os.makedirs(out, exist_ok=True)
    table.to_csv(os.path.join(out, "main_table.csv"), index=False, float_format="%.4f")

    show = ["selector", "k", "accuracy", "acc_lo", "acc_hi", "macro_f1", "f1_lo", "f1_hi"]
    show += [c for c in ("d_f1", "d_f1_lo", "d_f1_hi", "mcnemar_p", "mcnemar_p_holm",
                         "same_as_uniform", "select_ms_median", "any_correct") if c in table]
    print(f"{name}: {len(common)} clips from {ref['video_id'].nunique()} videos, "
          f"{args.n_boot} video-level bootstrap resamples")
    print(table[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if fallback:
        print(f"WARNING: no {args.pred} predictions, scored the generated answer instead: "
              + ", ".join(sorted(fallback)))

    plot_vs_k(table, args, os.path.join(out, "metric_vs_k.png"), name)
    plot_vs_cost(table, args, os.path.join(out, "metric_vs_cost.png"), name)
    plot_per_class(preds, y, ids, names, args, os.path.join(out, "per_class_f1.png"), name)
    if is_whole_phase(args.clip_len):
        length_table(preds, ref, y, args, os.path.join(out, "length_table.csv"))
    print(f"saved {out}/")


def _cols(metric):
    return ("accuracy", "acc_lo", "acc_hi") if metric == "accuracy" else ("macro_f1", "f1_lo",
                                                                          "f1_hi")


def plot_vs_k(table, args, path, title):
    m, lo, hi = _cols(args.metric)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rnd = table[table.selector.map(is_random)]
    if not rnd.empty:
        band = rnd.groupby("k")[m].agg(["min", "max"])
        ax.fill_between(band.index, band["min"], band["max"], color="0.85",
                        label=f"random ({rnd.selector.nunique()} seeds)")
    txt = table[table.selector == "text_only"]
    if not txt.empty:
        ax.axhline(txt[m].iloc[0], color="0.4", ls=":", label="text only")
    base = ~table.selector.map(is_random) & ~table.selector.map(is_variant)
    for sel, g in table[base & (table.selector != "text_only")].groupby("selector", sort=False):
        g = g.sort_values("k")
        style = dict(lw=2.5, color="black") if sel == "uniform" else (
            dict(ls="--", color="tab:red") if sel == "oracle" else {})
        ax.errorbar(g.k, g[m], yerr=[g[m] - g[lo], g[hi] - g[m]], marker="o", capsize=3,
                    label=sel, **style)
    ax.set_xlabel("K (frames shown to the model)")
    ax.set_ylabel(args.metric)
    ax.set_xticks(sorted(table.k[table.k > 0].unique()))
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_vs_cost(table, args, path, title):
    m, lo, hi = _cols(args.metric)
    t = table[(table.k == args.k_plot) & table.select_ms_median.notna()
              & ~table.selector.map(is_random)]
    if t.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = np.maximum(t.select_ms_median, 1e-3)
    ax.errorbar(x, t[m], yerr=[t[m] - t[lo], t[hi] - t[m]], fmt="o", capsize=3)
    for xi, yi, s in zip(x, t[m], t.selector):
        ax.annotate(s, (xi, yi), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("median selection time per clip (ms, log scale)")
    ax.set_ylabel(f"{args.metric} at K={args.k_plot}")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_per_class(preds, y, ids, names, args, path, title):
    sels = [s for (s, k) in preds if k == args.k_plot and not is_random(s)]
    if not sels:
        return
    ones = np.ones(len(y))
    grid = []
    for s in sels:
        pred = preds[s, args.k_plot]
        grid.append([float(macro_f1(ones, y, pred, [c])) for c in ids])
    grid = np.array(grid)
    fig, ax = plt.subplots(figsize=(1.6 * len(ids) + 2.5, 0.4 * len(sels) + 1.6))
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels([names[c] for c in ids], fontsize=8, rotation=20, ha="right")
    ax.set_yticks(range(len(sels)))
    ax.set_yticklabels(sels, fontsize=8)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if grid[i, j] > 0.5 else "black")
    ax.set_title(f"F1 per class, K={args.k_plot}  ({title})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def length_table(preds, ref, y, args, path):
    """Accuracy on the shorter and longer half of each class (split at the class median)."""
    lst = pd.read_csv(clips_path(args.meta_dir, args.split, args.clip_len, args.label_set,
                                 args.list_tag)).set_index("clip_id")
    dur = lst.loc[ref.index, "duration_sec"].to_numpy()
    long_ = np.zeros(len(y), bool)
    for c in np.unique(y):
        m = y == c
        long_[m] = dur[m] > np.median(dur[m])
    rows = []
    for (s, k), pred in preds.items():
        if s.startswith("text_only"):
            continue
        right = pred == y
        rows.append({"selector": s, "k": k,
                     "acc_short": right[~long_].mean(), "acc_long": right[long_].mean(),
                     "n_short": int((~long_).sum()), "n_long": int(long_.sum())})
    t = pd.DataFrame(rows)
    u = t[t.selector == "uniform"].set_index("k")
    for half in ("short", "long"):
        t[f"d_{half}_vs_uniform"] = t[f"acc_{half}"] - t.k.map(u[f"acc_{half}"])
    t.to_csv(path, index=False, float_format="%.4f")
    print("\naccuracy on the shorter / longer half of each class (whole phases):")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
