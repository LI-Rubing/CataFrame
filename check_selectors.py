"""Test frame selectors without loading the VLM (no GPU needed).

    python check_selectors.py                                  # all selectors, 8 val clips
    python check_selectors.py --selectors motion_max --limit 64
Needs cached frames (extract_frames.py). For every selector and K it checks that the output is
valid, that two runs give the same result and that the frames are left unmodified; it reports
  ms/clip     selection time, single CPU thread (a GPU method's GPU time is included)
  =uniform    share of selected frames that uniform also selects
  patterns    number of different selections over all clips (1 = same indices for every clip)
and saves one picture per clip, results/selector_check/{clip_id}_k{K}.png, with the frames
each selector picked. Exits with status 1 if any check fails.

Selectors that ask the model (uses_model) get a fake model here (FakeScorer in
frame_selectors/scorer.py): the rules are checked, but their picks and times mean nothing.
The oracle (uses_label) gets the clip's true class, as in run.py.
Try them for real with run.py on a few val clips.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # single-threaded timing; must be set before numpy loads

import argparse
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import clips_path, is_cached, parse_args
from frame_selectors import SELECTORS, check_selection, get_selector, uses_label, uses_model
from frame_selectors.scorer import FakeScorer
from label_sets import class_ids
from prompts import build_query
from run import load_frames


def check_one(selector, again, frames, k, query, n_classes, label):
    """Returns (indices, seconds). Raises if the selector breaks a rule of base.py."""
    before = [f.copy() for f in frames]

    def extra():
        out = {"scorer": FakeScorer(n_classes)} if uses_model(selector) else {}
        if uses_label(selector):
            out["label"] = label
        return out
    t0 = time.perf_counter()
    idx = selector.select(frames, k, query=query, **extra())
    sec = time.perf_counter() - t0
    idx = check_selection(idx, len(before), k)
    if len(frames) != len(before) or any(
            not np.array_equal(a, b) for a, b in zip(frames, before)):
        raise ValueError("selector modified the frames")
    idx2 = check_selection(again.select([f.copy() for f in before], k, query=query,
                                        **extra()), len(before), k)
    if idx2 != idx:
        raise ValueError(f"not deterministic: {idx} then {idx2}")
    return idx, sec


def plot_clip(path, title, frames, meta, picks):
    """One row per selector, one column per selected frame."""
    k = max(len(v) for v in picks.values())
    fig, axes = plt.subplots(len(picks), k, figsize=(2.6 * k + 0.6, 2.2 * len(picks) + 0.4),
                             squeeze=False)
    for row, (name, idx) in zip(axes, picks.items()):
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
        for ax, i in zip(row, idx):
            sec = (meta["frame_numbers"][i] - meta["start_frame"]) / meta["video_fps"]
            ax.imshow(frames[i])
            ax.set_title(f"#{i}  {sec:.1f} s", fontsize=8)
        row[0].set_ylabel(name, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selectors", nargs="+", default=None, help="default: the four CPU selectors")
    p.add_argument("--ks", type=int, nargs="+", default=[2, 4, 6])
    p.add_argument("--plot_k", type=int, default=4, help="K shown in the pictures; 0 = none")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--clip_len", type=float, default=10,
                   help="seconds; 0 = whole phase segments (see make_clips.py)")
    p.add_argument("--label_set", default="all10", help="all10 | rel4 (see label_sets.py)")
    p.add_argument("--list_tag", default="", help="which clip list, e.g. n100 (see README)")
    p.add_argument("--limit", type=int, default=8, help="only the first N clips")
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--results_dir", default="results")
    args = parse_args(p)
    cv2.setNumThreads(1)

    names = args.selectors or ["uniform", "uniform_ends", "sharpness_uniform", "hist_coverage"]
    unknown = [n for n in names if n not in SELECTORS]
    if unknown:
        raise SystemExit(f"unknown selectors {unknown}; available: {sorted(SELECTORS)}")
    clips = pd.read_csv(clips_path(args.meta_dir, args.split, args.clip_len, args.label_set,
                                   args.list_tag))
    clips = clips.head(args.limit)
    missing = [c for c in clips.clip_id if not is_cached(args.cache_dir, c)]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(clips)} clips have no cached frames "
                         f"(e.g. {missing[0]}); run extract_frames.py first")
    query = build_query(args.label_set)
    ids = class_ids(args.label_set)
    class_of = lambda c: getattr(c, "class_id", c.phase_id)  # all10 lists have no class_id
    ks = sorted(set(args.ks) | ({args.plot_k} if args.plot_k else set()))
    out_dir = os.path.join(args.results_dir, "selector_check")
    os.makedirs(out_dir, exist_ok=True)

    selectors, errors = {}, {}
    for n in names:
        try:
            selectors[n] = (get_selector(n), get_selector(n))  # 2nd one: determinism check
        except Exception as e:
            errors[n] = f"cannot create: {e!r}"
    uniform = get_selector("uniform")
    stats = {(n, k): {"sec": [], "same": [], "picks": set()} for n in selectors for k in ks}
    for c in clips.itertuples(index=False):
        frames, meta = load_frames(args.cache_dir, c.clip_id)
        shown = {}
        for n, (selector, again) in selectors.items():
            for k in ks:
                if n in errors:
                    break
                try:
                    idx, sec = check_one(selector, again, [f.copy() for f in frames], k, query,
                                         len(query), ids.index(int(class_of(c))))
                except Exception as e:
                    errors[n] = f"{c.clip_id}, k={k}: {e!r}"
                    break
                s = stats[n, k]
                s["sec"].append(sec)
                s["same"].append(len(set(idx) & set(uniform.select(frames, k))) / len(idx))
                s["picks"].add(tuple(idx))
                if k == args.plot_k:
                    shown[n] = idx
        if shown:
            plot_clip(os.path.join(out_dir, f"{c.clip_id}_k{args.plot_k}.png"),
                      f"{c.clip_id}   {getattr(c, 'class_name', c.phase_name)}",
                      frames, meta, shown)

    print(f"{len(clips)} clips from {args.split}, label_set={args.label_set}")
    print(f"{'selector':<20}{'k':>3}{'ms/clip':>10}{'=uniform':>10}{'patterns':>10}")
    for (n, k), s in stats.items():
        if n not in errors:
            fake = "  (fake model)" if uses_model(selectors[n][0]) else ""
            print(f"{n:<20}{k:>3}{np.mean(s['sec']) * 1000:>10.2f}{np.mean(s['same']):>10.0%}"
                  f"{len(s['picks']):>10}{fake}")
    for n, e in errors.items():
        print(f"FAIL {n}: {e}")
    if args.plot_k:
        print(f"pictures: {out_dir}/")
    if errors:
        raise SystemExit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
