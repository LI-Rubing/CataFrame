"""Scheme B step 2: pick frames per video for each method and budget."""
import argparse
import os
import time
import traceback

import numpy as np

from common import load_results, seed_everything
from frame_selectors import check_selection
from frame_selectors.budget import budget_methods, n_frames_for
from prompts import build_query
from timeline_common import add_common_args, append_jsonl, load_timeline, my_videos, result_file
from video_frames import VideoFrames


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p, model=False)
    p.add_argument("--methods", nargs="+", default=None,
                   help="default: all (motion/color/oracle expand to every alpha)")
    p.add_argument("--budgets", type=float, nargs="+", default=[2, 6, 12],
                   help="frames per minute")
    return p.parse_args(argv)  # no configs/default.yaml: its clip defaults do not apply


def main(argv=None):
    args = get_args(argv)
    seed_everything(args.seed)
    tl = load_timeline(args.meta_dir, args.split)
    videos = my_videos(tl, args)
    methods = budget_methods(args.methods, args.cache_dir)
    query = build_query(args.label_set)
    outs, done = {}, {}
    for name in methods:
        for N in args.budgets:
            path = result_file(args, f"Bsel_{name}_N{N:g}")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            outs[name, N], done[name, N] = path, load_results(path)
    todo = [v for v in videos if any(f"v{v}" not in d for d in done.values())]
    print(f"{len(methods)} methods x {len(args.budgets)} budgets, {len(videos)} videos, "
          f"{len(todo)} with work left")
    files = {key: open(path, "a") for key, path in outs.items()}
    failures = []
    try:
        for vi, v in enumerate(todo, 1):
            g = tl[tl.video_id == v].sort_values("sec")
            secs, phases = g.sec.to_numpy(), g.phase_id.to_numpy()
            boundaries = np.flatnonzero(phases[1:] != phases[:-1]) + 1
            vf = VideoFrames(args.cache_dir, v)
            frames = vf.get_many([vf.middle_frame(s) for s in secs])
            vf.close()
            context = {"query": query, "boundaries": boundaries.tolist()}
            for name, method in methods.items():
                for N in args.budgets:
                    if f"v{v}" in done[name, N]:
                        continue
                    n = n_frames_for(N, len(secs))
                    t0 = time.perf_counter()
                    try:
                        idx = check_selection(method.allocate(frames, n, context), len(secs), n)
                    except Exception as e:  # noqa: BLE001 - record, continue with the others
                        failures.append((name, N, v, repr(e)))
                        traceback.print_exc()
                        continue
                    append_jsonl(files[name, N], {
                        "clip_id": f"v{v}", "video_id": int(v), "method": name,
                        "frames_per_min": N, "n_seconds": int(len(secs)), "n_select": n,
                        "selected_secs": [int(secs[i]) for i in idx],
                        "uses_labels": bool(method.uses_labels),
                        "select_sec": round(time.perf_counter() - t0, 4), "scheme": "B"})
            print(f"\r  videos {vi}/{len(todo)}", end="", flush=True)
        print()
    finally:
        for f in files.values():
            f.close()
    for name, N, v, err in failures:
        print(f"FAILED {name} N={N:g} video {v}: {err}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
