"""Evaluate scheme A/B timelines, writes eval/summary.csv."""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

from common import model_short
from label_sets import class_ids, class_names
from timeline_common import RESULTS_DIR, load_merged, load_timeline, setting_names

INVALID = -1
FAMILIES = ("motion", "color", "oracle")


# ---------------------------------------------------------------- per-second predictions
def preds_window(records: dict, tl: pd.DataFrame) -> dict:
    """{video_id: array of predictions aligned with the video's timeline seconds}."""
    out = {}
    by_video = {}
    for r in records.values():
        by_video.setdefault(r["video_id"], []).append(r)
    for v, g in tl.groupby("video_id"):
        if v not in by_video:
            continue
        secs = g.sec.to_numpy()
        pred = np.full(len(secs), np.nan)
        for r in by_video[v]:
            p = r["pred_class_id"] if r["pred_class_id"] is not None else INVALID
            pred[(secs >= r["start_sec"]) & (secs < r["end_sec"])] = p
        if not np.isnan(pred).any():
            out[v] = pred.astype(int)
    return out


def nearest_selected(secs: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """For every second, the selected second nearest to it (ties: the earlier one)."""
    selected = np.sort(selected)
    j = np.searchsorted(selected, secs).clip(1, len(selected) - 1) if len(selected) > 1 else None
    if j is None:
        return np.full(len(secs), selected[0])
    left, right = selected[j - 1], selected[j]
    return np.where(np.abs(secs - left) <= np.abs(right - secs), left, right)


def dense_lookup(dense: dict) -> dict:
    return {(r["video_id"], r["sec"]): (r["pred_class_id"] if r["pred_class_id"] is not None
                                        else INVALID) for r in dense.values()}


def preds_budget(records: dict, tl: pd.DataFrame, answer: dict) -> dict:
    out = {}
    for r in records.values():
        v = r["video_id"]
        secs = tl.loc[tl.video_id == v, "sec"].to_numpy()
        src = nearest_selected(secs, np.asarray(r["selected_secs"]))
        try:
            out[v] = np.array([answer[v, int(s)] for s in src])
        except KeyError:
            continue  # dense answers missing for this video: skip it
    return out


def preds_dense(answer: dict, tl: pd.DataFrame) -> dict:
    out = {}
    for v, g in tl.groupby("video_id"):
        try:
            out[v] = np.array([answer[v, int(s)] for s in g.sec])
        except KeyError:
            continue
    return out


# ---------------------------------------------------------------- metrics
def segments(labels):
    """[(label, start, end_exclusive)] of runs of equal labels."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((labels[start], start, i))
            start = i
    return out


def edit_score(pred, gt) -> float:
    p = [s[0] for s in segments(pred)]
    g = [s[0] for s in segments(gt)]
    d = np.zeros((len(p) + 1, len(g) + 1))
    d[:, 0], d[0, :] = np.arange(len(p) + 1), np.arange(len(g) + 1)
    for i in range(1, len(p) + 1):
        for j in range(1, len(g) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (p[i - 1] != g[j - 1]))
    return (1 - d[-1, -1] / max(len(p), len(g))) * 100


def f1_overlap(pred, gt, threshold: float) -> float:
    ps, gs = segments(pred), segments(gt)
    used = np.zeros(len(gs), bool)
    tp = fp = 0
    for label, s, e in ps:
        best, best_j = 0.0, -1
        for j, (gl, gs_, ge) in enumerate(gs):
            if gl != label:
                continue
            inter = max(0, min(e, ge) - max(s, gs_))
            iou = inter / (max(e, ge) - min(s, gs_))
            if iou > best:
                best, best_j = iou, j
        if best >= threshold and not used[best_j]:
            tp += 1
            used[best_j] = True
        else:
            fp += 1
    fn = len(gs) - used.sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) * 100 if precision + recall else 0.0


def video_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Metrics on the scored seconds (gt > 0) of one video."""
    m = gt > 0
    p, g = pred[m], gt[m]
    return {"acc": float((p == g).mean()), "edit": edit_score(p, g),
            **{f"f1@{t}": f1_overlap(p, g, t / 100) for t in (10, 25, 50)}}


def evaluate(preds: dict, tl: pd.DataFrame, ids) -> tuple[dict, dict]:
    """(summary metrics, {video: per-video scores})."""
    per_video, P, G = {}, [], []
    for v, pred in preds.items():
        gt = tl.loc[tl.video_id == v, "class_id"].to_numpy()
        if (gt > 0).any():
            per_video[v] = video_scores(pred, gt)
        P.append(pred[gt > 0])
        G.append(gt[gt > 0])
    P, G = np.concatenate(P), np.concatenate(G)
    f1s, recall = [], {}
    for c in ids:
        tp, fp, fn = ((P == c) & (G == c)).sum(), ((P == c) & (G != c)).sum(), ((P != c) & (G == c)).sum()
        f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        recall[f"recall_{c}"] = tp / (tp + fn) if tp + fn else np.nan
    pv = pd.DataFrame(per_video).T
    row = {"n_videos": len(per_video), "acc_video_mean": pv.acc.mean(),
           "acc_pooled": float((P == G).mean()), "macro_f1": float(np.mean(f1s)),
           "invalid_rate": float((P == INVALID).mean()),
           **{k: pv[k].mean() for k in ("edit", "f1@10", "f1@25", "f1@50")}, **recall}
    return row, per_video


def paired_bootstrap(a: dict, b: dict, n: int = 2000, seed: int = 0):
    """95 % CI of mean(a - b) over the videos both have (video accuracies)."""
    videos = sorted(set(a) & set(b))
    d = np.array([a[v]["acc"] - b[v]["acc"] for v in videos])
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ---------------------------------------------------------------- settings
def describe(name: str, records: dict) -> dict:
    r = next(iter(records.values()))
    if name.startswith("A_"):
        return {"scheme": "A", "method": r["selector"], "frames_per_min": r["frames_per_min"],
                "window_sec": r["window_sec"], "k": r["k"], "n_model_calls": len(records),
                "n_images": sum(len(x["selected_indices"]) for x in records.values())}
    if name.startswith("Bsel_"):
        n = sum(x["n_select"] for x in records.values())
        return {"scheme": "B", "method": r["method"], "frames_per_min": r["frames_per_min"],
                "window_sec": None, "k": 1, "n_model_calls": n, "n_images": n,
                "uses_labels": r.get("uses_labels", False)}
    return {"scheme": "B", "method": "dense (every second)", "frames_per_min": 60,
            "window_sec": None, "k": 1, "n_model_calls": len(records),
            "n_images": len(records)}


def family_alpha(method: str):
    m = re.fullmatch(r"(motion|color|oracle)_a([0-9.]+)", method)
    return (m.group(1), float(m.group(2))) if m else (None, None)


# ---------------------------------------------------------------- pictures
def plot_timelines(video_preds: dict, tl, out_dir, names, label_set):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    os.makedirs(out_dir, exist_ok=True)
    cnames = class_names(label_set)
    colors = ["black", "#d9d9d9", "#4C78A8", "#F58518", "#54A24B", "#B279A2"]  # inv, other, 1-4
    cmap = ListedColormap(colors)
    for v, g in tl.groupby("video_id"):
        rows = [("truth", g.class_id.to_numpy())]
        rows += [(lab, video_preds[n][v]) for lab, n in names if v in video_preds.get(n, {})]
        fig, ax = plt.subplots(figsize=(12, 0.45 * len(rows) + 1.1))
        img = np.stack([np.where(r == INVALID, -1, r) for _, r in rows]) + 1
        ax.imshow(img, aspect="auto", cmap=cmap, vmin=0, vmax=5, interpolation="nearest",
                  extent=(g.sec.iloc[0], g.sec.iloc[-1] + 1, len(rows) - 0.5, -0.5))
        ax.set_yticks(range(len(rows)), [lab for lab, _ in rows], fontsize=8)
        ax.set_xlabel("second")
        handles = [Patch(color=colors[c + 1], label=cnames[c]) for c in sorted(cnames)]
        handles += [Patch(color=colors[1], label="other (not scored)"),
                    Patch(color=colors[0], label="invalid answer")]
        ax.legend(handles=handles, fontsize=7, ncol=6, loc="upper center",
                  bbox_to_anchor=(0.5, -0.35 if len(rows) < 6 else -0.2), frameon=False)
        ax.set_title(f"video {v}", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"v{v}.png"), dpi=110)
        plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--label_set", default="rel4")
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--timeline_dir", default=RESULTS_DIR,
                   help="results of the timeline experiment (not the clip results dir)")
    p.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--quant", default="none")
    p.add_argument("--plot_budget", type=float, default=6, help="budget shown in the pictures")
    p.add_argument("--plot_videos", type=int, default=12)
    args = p.parse_args()  # no configs/default.yaml: its clip defaults (model, k) do not apply

    tl = load_timeline(args.meta_dir, args.split)
    ids = class_ids(args.label_set)
    ms = model_short(args.model, args.quant)
    dense_name = f"B_dense_{ms}"
    dense = load_merged(args.timeline_dir, args.split, dense_name)
    answer = dense_lookup(dense) if dense else {}

    settings = {}  # name -> (description, {video: preds})
    if dense:
        settings[dense_name] = (describe(dense_name, dense), preds_dense(answer, tl))
    for name in setting_names(args.timeline_dir, args.split, "A_"):
        if not name.endswith(ms):
            continue
        recs = load_merged(args.timeline_dir, args.split, name)
        if recs:
            settings[name] = (describe(name, recs), preds_window(recs, tl))
    if answer:
        for name in setting_names(args.timeline_dir, args.split, "Bsel_"):
            recs = load_merged(args.timeline_dir, args.split, name)
            if recs:  # empty if the method failed on every video (e.g. FOCUS underfilling)
                settings[name] = (describe(name, recs), preds_budget(recs, tl, answer))
    if not settings:
        raise SystemExit(f"no timeline results in {args.timeline_dir}/{args.split}/")

    n_videos = tl.video_id.nunique()
    rows, per_video = [], {}
    for name, (desc, preds) in settings.items():
        if not preds:
            print(f"skip {name}: no complete video")
            continue
        row, pv = evaluate(preds, tl, ids)
        per_video[name] = pv
        rows.append({"setting": name, **desc, **row})
        if row["n_videos"] < n_videos:
            print(f"NOTE {name}: only {row['n_videos']} of {n_videos} videos complete")
    df = pd.DataFrame(rows)

    # paired comparison with uniform at the same scheme and budget
    for i, r in df.iterrows():
        base = df[(df.scheme == r.scheme) & (df.method == "uniform")
                  & (df.frames_per_min == r.frames_per_min)]
        if r.method == "uniform" or base.empty:
            continue
        d, lo, hi = paired_bootstrap(per_video[r.setting], per_video[base.iloc[0].setting])
        df.loc[i, ["diff_vs_uniform", "ci_low", "ci_high"]] = d, lo, hi

    # alpha: choose on val, apply on test
    choice_path = os.path.join(args.timeline_dir, "alpha_choice.json")
    fam = df.method.map(lambda m: family_alpha(m)[0])
    if args.split == "val":
        choice = {}
        for f in FAMILIES:
            sub = df[(fam == f) & (df.scheme == "B")]
            if not sub.empty:
                means = sub.groupby("method").acc_video_mean.mean()
                choice[f] = family_alpha(means.idxmax())[1]
        if choice:
            with open(choice_path, "w") as fh:
                json.dump({"chosen_on": "val", "alphas": choice,
                           "rule": "best mean acc_video_mean over budgets"}, fh, indent=1)
            print(f"alpha chosen on val: {choice} -> {choice_path}")
    choice = json.load(open(choice_path))["alphas"] if os.path.exists(choice_path) else {}
    df["chosen"] = [(family_alpha(m)[1] == choice.get(family_alpha(m)[0])) if family_alpha(m)[0]
                    else True for m in df.method]

    df = df.sort_values(["scheme", "frames_per_min", "method"]).reset_index(drop=True)
    out_dir = os.path.join(args.timeline_dir, args.split, "eval")
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "summary.csv"), index=False, float_format="%.4f")
    show = ["scheme", "method", "frames_per_min", "n_videos", "acc_video_mean", "macro_f1",
            "edit", "f1@25", "diff_vs_uniform", "ci_low", "ci_high", "n_model_calls"]
    print(df[df.chosen][[c for c in show if c in df]].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"saved {out_dir}/summary.csv (all alphas; printed: chosen alphas only)")

    # pictures at one budget
    pick = [("dense 60/min", dense_name)] if dense else []
    for scheme, method in [("A", "uniform"), ("B", "uniform"), ("B", "motion"), ("B", "color"),
                           ("B", "oracle")]:
        sub = df[(df.scheme == scheme) & (df.frames_per_min == args.plot_budget) & df.chosen]
        sub = sub[sub.method.str.startswith(method)]
        if not sub.empty:
            pick.append((f"{scheme} {sub.iloc[0].method} {args.plot_budget:g}/min",
                         sub.iloc[0].setting))
    plot_tl = tl[tl.video_id.isin(sorted(tl.video_id.unique())[:args.plot_videos])]
    plot_timelines({n: settings[n][1] for _, n in pick}, plot_tl,
                   os.path.join(out_dir, "timelines"), pick, args.label_set)
    print(f"pictures: {out_dir}/timelines/")


if __name__ == "__main__":
    main()
