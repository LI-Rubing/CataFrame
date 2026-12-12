"""[3] Video-level split (stratified by surgeon) + fixed clip list.

    python make_clips.py --split val --clip_len 10 --clips_per_phase 10
Outputs: {meta_dir}/splits.json (created once, then reused)
         {meta_dir}/clips_{split}_len{L}[_{label_set}][_{list_tag}].csv
         (created once; use --force to regenerate)

A clip is a fixed-length window lying entirely inside one contiguous same-phase
segment, so it has exactly one phase label.
Rows are ordered round-robin over phases, so `run.py --limit N` stays phase-balanced.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from common import clips_path, fmt_num, parse_args
from label_sets import classes


def make_splits(videos: pd.DataFrame, n_val: int, seed: int) -> dict:
    """Pick ~n_val videos for val, stratified by surgeon; the rest is test."""
    rng = np.random.default_rng(seed)
    by_surgeon = {s: sorted(g.video_id.tolist()) for s, g in videos.groupby("surgeon")}
    total = len(videos)
    # proportional allocation, at least 1 per surgeon (if the surgeon has >= 2 videos)
    alloc = {s: max(1 if len(v) >= 2 else 0, round(n_val * len(v) / total))
             for s, v in by_surgeon.items()}
    # fix rounding so the total is exactly n_val
    order = sorted(by_surgeon, key=lambda s: -len(by_surgeon[s]))
    i = 0
    while sum(alloc.values()) != n_val:
        s = order[i % len(order)]
        if sum(alloc.values()) < n_val and alloc[s] < len(by_surgeon[s]) - 1:
            alloc[s] += 1
        elif sum(alloc.values()) > n_val and alloc[s] > 1:
            alloc[s] -= 1
        i += 1
        if i > 100 * len(order):
            raise ValueError(f"cannot split into {n_val} val videos with per-surgeon counts {by_surgeon}")
    val = []
    for s in sorted(by_surgeon):
        vids = list(by_surgeon[s])
        rng.shuffle(vids)
        val += vids[:alloc[s]]
    val = sorted(int(v) for v in val)
    test = sorted(int(v) for v in videos.video_id if v not in set(val))
    return {"seed": seed, "n_val": len(val), "n_test": len(test),
            "val_per_surgeon": {str(s): int(a) for s, a in alloc.items()},
            "val": val, "test": test}


def candidate_clips(seg: pd.DataFrame, fps_of: dict, clip_len: float, stride: float,
                    margin: float = 0.0):
    """All sliding windows inside each segment. Returns (DataFrame, skipped-per-phase).

    `margin` seconds are cut from both ends of every segment first: phase boundaries are
    only accurate to +/- 1 s (dataset README), and the last phase runs until the end of
    the video although surgery usually stops a few seconds earlier.
    """
    rows, skipped = [], defaultdict(int)
    for r in seg.itertuples(index=False):
        fps = fps_of[r.video_id]
        L = int(round(clip_len * fps))
        S = int(round(stride * fps))
        M = int(round(margin * fps))
        first, last = r.start_frame + M, r.end_frame - M
        if last - first + 1 < L:
            skipped[r.phase_id] += 1
            continue
        for s in range(first, last - L + 2, S):
            rows.append({"video_id": r.video_id, "phase_id": r.phase_id,
                         "phase_name": r.phase_name, "start_frame": s,
                         "end_frame": s + L - 1})
    return pd.DataFrame(rows), skipped


def sample_spread(cands: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """Sample n clips, spreading them over as many videos as possible (round-robin)."""
    per_video = {v: g.sample(frac=1, random_state=int(rng.integers(1 << 31)))
                 for v, g in cands.groupby("video_id")}
    videos = list(per_video)
    rng.shuffle(videos)
    picked, depth = [], 0
    while len(picked) < n:
        progressed = False
        for v in videos:
            g = per_video[v]
            if depth < len(g):
                picked.append(g.iloc[depth])
                progressed = True
                if len(picked) == n:
                    break
        if not progressed:
            break
        depth += 1
    return pd.DataFrame(picked)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--clip_len", type=float, default=10)
    p.add_argument("--stride", type=float, default=None, help="seconds; default = clip_len")
    p.add_argument("--margin_sec", type=float, default=1.0,
                   help="seconds cut from both ends of every segment before cutting clips")
    p.add_argument("--clips_per_phase", type=int, default=10,
                   help="clips per CLASS; a merged class takes equal shares from its phases")
    p.add_argument("--label_set", default="all10", help="all10 | rel4 (see label_sets.py)")
    p.add_argument("--list_tag", default="",
                   help="added to the file name, to keep several lists side by side (e.g. n100)")
    p.add_argument("--n_val_videos", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="overwrite an existing clip list")
    args = parse_args(p)
    stride = args.stride or args.clip_len

    videos = pd.read_csv(os.path.join(args.meta_dir, "videos.csv"))
    seg = pd.read_csv(os.path.join(args.meta_dir, "segments.csv"))

    # ---- split (fixed once created) ----
    split_file = os.path.join(args.meta_dir, "splits.json")
    if os.path.exists(split_file):
        with open(split_file) as f:
            splits = json.load(f)
        print(f"using existing {split_file} (val={splits['n_val']}, test={splits['n_test']})")
    else:
        splits = make_splits(videos, args.n_val_videos, args.seed)
        with open(split_file, "w") as f:
            json.dump(splits, f, indent=1)
        print(f"created {split_file} (val={splits['n_val']}, test={splits['n_test']})")
    sur = videos.set_index("video_id")["surgeon"]
    for name in ("val", "test"):
        cnt = sur.loc[splits[name]].value_counts().sort_index().to_dict()
        print(f"  {name}: videos per surgeon {cnt}")

    # ---- clip list (fixed once created) ----
    out = clips_path(args.meta_dir, args.split, args.clip_len, args.label_set, args.list_tag)
    if os.path.exists(out) and not args.force:
        print(f"{out} already exists; it is fixed and shared. Use --force to regenerate.")
        return

    seg = seg[seg.video_id.isin(splits[args.split])]
    fps_of = videos.set_index("video_id")["fps"].to_dict()
    cands, skipped = candidate_clips(seg, fps_of, args.clip_len, stride, args.margin_sec)
    phase_names = seg.drop_duplicates("phase_id").set_index("phase_id")["phase_name"].to_dict()

    rng = np.random.default_rng(args.seed)
    per_class = []
    print(f"\nsplit={args.split} label_set={args.label_set} clip_len={fmt_num(args.clip_len)}s "
          f"stride={fmt_num(stride)}s margin={fmt_num(args.margin_sec)}s")
    print(f"{'class <- phase':<40}{'segments':>9}{'too_short':>10}{'candidates':>11}"
          f"{'videos':>7}{'picked':>7}")
    for cid, cname, pids in classes(args.label_set):
        # equal share per source phase (remainder goes to the first phases)
        shares = [args.clips_per_phase // len(pids) + (i < args.clips_per_phase % len(pids))
                  for i in range(len(pids))]
        parts = []
        for pid, n in zip(pids, shares):
            c = cands[cands.phase_id == pid] if len(cands) else cands
            n_seg = int((seg.phase_id == pid).sum())
            if len(c) < n:
                print(f"  WARNING: phase {pid} ({phase_names[pid]}) has only {len(c)} candidate "
                      f"clips < {n}; using all of them")
            sp = sample_spread(c, n, rng) if len(c) else c
            sp = sp.reset_index(drop=True)
            sp["rank"] = range(len(sp))  # sampling order is round-robin over videos
            parts.append(sp)
            label = f"{cid}. {cname} <- {pid}" if len(pids) > 1 or cname != phase_names[pid] \
                else f"{cid}. {cname}"
            print(f"{label:<40}{n_seg:>9}{skipped.get(pid, 0):>10}{len(c):>11}"
                  f"{c.video_id.nunique() if len(c) else 0:>7}{len(sp):>7}")
        s_ = pd.concat(parts).sort_values(["rank", "phase_id"], kind="stable").reset_index(drop=True)
        s_["rank"] = range(len(s_))
        s_["class_id"], s_["class_name"] = cid, cname
        per_class.append(s_)

    # round-robin over classes so that --limit N keeps classes balanced
    clips = pd.concat(per_class).sort_values(["rank", "class_id"], kind="stable")
    clips["clip_len_sec"] = float(args.clip_len)
    clips["clip_id"] = [f"v{v}_f{s}_L{fmt_num(args.clip_len)}"
                        for v, s in zip(clips.video_id, clips.start_frame)]
    clips = clips[["clip_id", "video_id", "class_id", "class_name", "phase_id", "phase_name",
                   "start_frame", "end_frame", "clip_len_sec"]]
    assert clips.clip_id.is_unique
    clips.to_csv(out, index=False)
    print(f"\nsaved {out}: {len(clips)} clips from {clips.video_id.nunique()} videos")


if __name__ == "__main__":
    main()
