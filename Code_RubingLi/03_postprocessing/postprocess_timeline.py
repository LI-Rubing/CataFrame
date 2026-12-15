"""Calibration, phase-order Viterbi and IOL split on the saved 8B probabilities.

Fit on val, then apply to test.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common import model_short
from evaluate_timeline import (describe, evaluate, family_alpha, nearest_selected,
                               paired_bootstrap)
from label_sets import class_ids
from timeline_common import RESULTS_DIR, load_merged, load_timeline, setting_names

ORDER = {"rel4": [1, 2, 3, 4, 3]}   # states of the phase-order model, as class ids
# duration variant: the lens-implantation block and the I/A after it look the same to the model,
# so they are one last state, cut at fraction f (fitted on val): (order, head, tail)
ORDER_DUR = {"rel4": ([1, 2, 3, 4], 4, 3)}
F_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)
FIXED_CLASS = {"rel4": 2}           # its bias stays 0 (only differences of biases matter)
GRID = np.arange(-4.0, 4.01, 0.25)
EPS = 1e-6


# ---------------------------------------------------------------- per-second log-probabilities
def _logp(r, n):
    p = r.get("probs")
    if not p:
        return np.full(n, -np.log(n))  # no probabilities: no information
    return np.log(np.clip(np.asarray(p, float), EPS, None))


def logp_window(recs, tl, n):
    by_video = {}
    for r in recs.values():
        by_video.setdefault(r["video_id"], []).append(r)
    out = {}
    for v, g in tl.groupby("video_id"):
        if v not in by_video:
            continue
        secs = g.sec.to_numpy()
        L = np.full((len(secs), n), np.nan)
        for r in by_video[v]:
            L[(secs >= r["start_sec"]) & (secs < r["end_sec"])] = _logp(r, n)
        if not np.isnan(L).any():
            out[v] = L
    return out


def logp_dense(dense_lp, tl):
    out = {}
    for v, g in tl.groupby("video_id"):
        try:
            out[v] = np.stack([dense_lp[v, int(s)] for s in g.sec])
        except KeyError:
            continue
    return out


def logp_budget(recs, tl, dense_lp):
    out = {}
    for r in recs.values():
        v = r["video_id"]
        secs = tl.loc[tl.video_id == v, "sec"].to_numpy()
        src = nearest_selected(secs, np.asarray(r["selected_secs"]))
        try:
            out[v] = np.stack([dense_lp[v, int(s)] for s in src])
        except KeyError:
            continue
    return out


# ---------------------------------------------------------------- decoding
def viterbi_order(L, states):
    """Viterbi: stay or move to a later state."""
    E = L[:, states]                       # T x S
    T, S = E.shape
    D = E[0].copy()
    back = np.zeros((T, S), np.int16)
    for t in range(1, T):
        # best predecessor among states <= s: running max over D
        best_val = np.maximum.accumulate(D)
        best_arg = np.zeros(S, np.int64)
        cur = 0
        for s in range(S):                 # S = 5: cheap
            if D[s] >= D[cur]:
                cur = s
            best_arg[s] = cur
        back[t] = best_arg
        D = best_val + E[t]
    s = int(D.argmax())
    path = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = back[t, s]
    return np.asarray(states)[path]


def decode(lps, bias, ids, order, split=None):
    """Predicted classes per video. split=(f, head, tail) cuts the last block at f."""
    ids = np.asarray(ids)
    out = {}
    for v, L in lps.items():
        Lb = L + bias
        if order is None:
            out[v] = ids[Lb.argmax(1)]
            continue
        states = [int(np.where(ids == c)[0][0]) for c in order]
        pred = ids[viterbi_order(Lb, states)]
        if split is not None:
            f, head, tail = split
            idx = np.where(pred == order[-1])[0]
            if len(idx):
                start = idx[0]
                cut = start + int(round(f * (len(pred) - start)))
                pred[start:cut], pred[cut:] = head, tail
        out[v] = pred
    return out


def video_mean_acc(preds, gts):
    accs = []
    for v, p in preds.items():
        m = gts[v] > 0
        if m.any():
            accs.append((p[m] == gts[v][m]).mean())
    return float(np.mean(accs))


def macro_f1(preds, gts):
    P = np.concatenate([p[gts[v] > 0] for v, p in preds.items()])
    G = np.concatenate([gts[v][gts[v] > 0] for v in preds])
    f1s = []
    for c in np.unique(G):
        tp, fp, fn = ((P == c) & (G == c)).sum(), ((P == c) & (G != c)).sum(), ((P != c) & (G == c)).sum()
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


OBJECTIVES = {"acc": video_mean_acc, "f1": macro_f1}


def fit_bias(lps, gts, ids, fixed, order, objective="acc", split_classes=None, rounds=3):
    """Coordinate ascent on the class biases (and on f when splitting)."""
    score_of = OBJECTIVES[objective]
    free = [i for i, c in enumerate(ids) if c != fixed]

    def score(b, ff):
        sp = (ff, *split_classes) if split_classes else None
        return score_of(decode(lps, b, ids, order, sp), gts)

    starts = [0.0]
    if split_classes:
        head_i = list(ids).index(split_classes[0])
        starts = [0.0, 1.5, 3.0]
    result = None
    for start in starts:
        bias = np.zeros(len(ids))
        f = None
        if split_classes:
            bias[head_i] = start
            f = 0.35
        best = score(bias, f)
        for _ in range(rounds):
            changed = False
            for i in free:
                for val in GRID:
                    if val == bias[i]:
                        continue
                    trial = bias.copy()
                    trial[i] = val
                    s = score(trial, f)
                    if s > best + 1e-9:
                        best, bias, changed = s, trial, True
            if split_classes:
                for ff in F_GRID:
                    s = score(bias, ff)
                    if s > best + 1e-9:
                        best, f, changed = s, float(ff), True
            if not changed:
                break
        if result is None or best > result[2] + 1e-9:
            result = (bias, f, best)
    return result


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--label_set", default="rel4")
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--timeline_dir", default=RESULTS_DIR)
    p.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--quant", default="none")
    p.add_argument("--only", nargs="*", default=None,
                   help="settings to process (default: all with results; on test: those "
                        "calibrated on val)")
    args = p.parse_args()

    ids = class_ids(args.label_set)
    n = len(ids)
    order, fixed = ORDER[args.label_set], FIXED_CLASS[args.label_set]
    tl = load_timeline(args.meta_dir, args.split)
    gts = {v: g.class_id.to_numpy() for v, g in tl.groupby("video_id")}
    ms = model_short(args.model, args.quant)
    calib_path = os.path.join(args.timeline_dir, f"calibration_{args.label_set}.json")
    alpha_path = os.path.join(args.timeline_dir, "alpha_choice.json")
    alphas = json.load(open(alpha_path))["alphas"] if os.path.exists(alpha_path) else {}

    dense_name = f"B_dense_{ms}"
    dense = load_merged(args.timeline_dir, args.split, dense_name)
    dense_lp = {(r["video_id"], r["sec"]): _logp(r, n) for r in dense.values()}

    names = [dense_name] if dense else []
    names += [x for x in setting_names(args.timeline_dir, args.split, "A_") if x.endswith(ms)]
    for x in setting_names(args.timeline_dir, args.split, "Bsel_"):
        fam, a = family_alpha(x[len("Bsel_"):].rsplit("_N", 1)[0])
        if fam is None or alphas.get(fam) == a:   # only the alpha chosen on val
            names.append(x)
    calib = json.load(open(calib_path)) if args.split == "test" else {}
    if args.only is not None:
        names = [x for x in names if x in args.only]
    if args.split == "test":
        names = [x for x in names if x in calib]

    dur_order, head, tail = ORDER_DUR[args.label_set]
    fitted = {  # variant -> (order, objective, split classes); fitted on val
        "calib": (None, "acc", None),
        "calib+order": (order, "acc", None),
        "calib+order/F1": (order, "f1", None),
        "calib+order+dur": (dur_order, "acc", (head, tail)),
        "calib+order+dur/F1": (dur_order, "f1", (head, tail)),
    }
    rows, per_video = [], {}
    for name in names:
        recs = dense if name == dense_name else load_merged(args.timeline_dir, args.split, name)
        if not recs:
            continue
        if name.startswith("A_"):
            lps = logp_window(recs, tl, n)
        elif name.startswith("Bsel_"):
            lps = logp_budget(recs, tl, dense_lp)
        else:
            lps = logp_dense(dense_lp, tl)
        if not lps:
            continue
        if args.split == "val":
            calib[name] = {}
            for variant, (ordr, obj, spl) in fitted.items():
                b, f, _ = fit_bias(lps, gts, ids, fixed, ordr, obj, spl)
                calib[name][variant] = {"bias": b.tolist(), "f": f}
        desc = describe(name, recs)
        for variant in ["raw", "order", *fitted]:
            if variant == "raw":
                bias, ordr, sp = np.zeros(n), None, None
            elif variant == "order":
                bias, ordr, sp = np.zeros(n), order, None
            else:
                ordr, _, spl = fitted[variant]
                bias, f = np.asarray(calib[name][variant]["bias"]), calib[name][variant]["f"]
                sp = (f, *spl) if spl else None
            row, pv = evaluate(decode(lps, bias, ids, ordr, sp), tl, ids)
            per_video[name, variant] = pv
            rows.append({"setting": name, "variant": variant, **desc, **row,
                         "bias": " ".join(f"{x:+.2f}" for x in bias),
                         "split_f": sp[0] if sp else None})
        print(f"done {name}", flush=True)

    if args.split == "val":
        with open(calib_path, "w") as fh:
            json.dump(calib, fh, indent=1)
        print(f"calibration chosen on val -> {calib_path}")

    df = pd.DataFrame(rows)
    # paired bootstrap: each variant vs raw of the same setting, and vs uniform (same variant)
    for i, r in df.iterrows():
        if r.variant != "raw":
            d, lo, hi = paired_bootstrap(per_video[r.setting, r.variant],
                                         per_video[r.setting, "raw"])
            df.loc[i, ["diff_vs_raw", "raw_ci_low", "raw_ci_high"]] = d, lo, hi
        base = df[(df.scheme == r.scheme) & (df.method == "uniform") & (df.variant == r.variant)
                  & (df.frames_per_min == r.frames_per_min)]
        if r.method != "uniform" and not base.empty:
            d, lo, hi = paired_bootstrap(per_video[r.setting, r.variant],
                                         per_video[base.iloc[0].setting, r.variant])
            df.loc[i, ["diff_vs_uniform", "ci_low", "ci_high"]] = d, lo, hi
    df = df.sort_values(["scheme", "frames_per_min", "method", "variant"]).reset_index(drop=True)
    out_dir = os.path.join(args.timeline_dir, args.split, "eval")
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "postprocess.csv"), index=False, float_format="%.4f")

    wide = df.pivot_table(index=["scheme", "frames_per_min", "method"], columns="variant",
                          values="acc_video_mean")[["raw", "calib", "order", "calib+order",
                                                    "calib+order/F1", "calib+order+dur",
                                                    "calib+order+dur/F1"]]
    print(wide.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"saved {out_dir}/postprocess.csv")


if __name__ == "__main__":
    main()
