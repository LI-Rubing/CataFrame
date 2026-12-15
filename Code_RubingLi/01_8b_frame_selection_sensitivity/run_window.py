"""Scheme A: fixed windows, k frames per window."""
import argparse
import os
import time

import numpy as np
from PIL import Image

from common import load_results, seed_everything
from frame_selectors import get_selector, selector_key, uses_model
from frame_selectors.scorer import ClassScorer
from frame_selectors.uniform import midpoint_indices
from prompts import PROMPT_VERSION, build_prompt, build_query, n_scored_options, parse_output
from run import load_vlm, select_cached
from timeline_common import (add_common_args, append_jsonl, load_timeline, my_videos,
                             result_file)
from video_frames import VideoFrames, frame_cache_id


def windows_of(secs: list[int], window_sec: int):
    first, last = secs[0], secs[-1]
    return [(s, min(s + window_sec, last + 1)) for s in range(first, last + 1, window_sec)]


def window_candidates(vf: VideoFrames, start: int, end: int, n_candidates: int) -> list[int]:
    frames = vf.frames_of_seconds(range(start, end))
    if len(frames) > n_candidates:
        frames = [frames[i] for i in midpoint_indices(len(frames), n_candidates)]
    return frames


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--selector", default="uniform")
    p.add_argument("--window_sec", type=int, default=10)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--n_candidates", type=int, default=50)
    return p.parse_args(argv)  # no configs/default.yaml: its clip defaults do not apply


def run(args, get_vlm=load_vlm):
    seed_everything(args.seed)
    tl = load_timeline(args.meta_dir, args.split)
    videos = my_videos(tl, args)
    out_path = result_file(args, f"A_{args.selector}_W{args.window_sec}_k{args.k}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = load_results(out_path)

    selector = get_selector(args.selector, args.cache_dir)
    query = build_query(args.label_set)
    n_options = n_scored_options(args.label_set)
    key = selector_key(selector, query, {"model": args.model, "quant": args.quant,
                                         "model_revision": args.model_revision,
                                         "prompt_version": PROMPT_VERSION})
    if done and {r.get("selector_key") for r in done.values()} != {key}:
        raise SystemExit(f"{out_path} was made with another version of {args.selector!r} or "
                         f"another prompt; rename or delete it.")
    if done and {r.get("model_revision") for r in done.values()} != {args.model_revision}:
        raise SystemExit(f"{out_path} uses another checkpoint revision; rename or delete it.")

    jobs = []  # (video_id, start, end)
    for v in videos:
        secs = tl.loc[tl.video_id == v, "sec"].tolist()
        jobs += [(v, s, e) for s, e in windows_of(secs, args.window_sec)
                 if f"v{v}_W{args.window_sec}_s{s}" not in done]
    n_all = sum(len(windows_of(tl.loc[tl.video_id == v, "sec"].tolist(), args.window_sec))
                for v in videos)
    print(f"{out_path}\n  {len(videos)} videos, {n_all} windows, {len(jobs)} to run")
    if not jobs:
        return out_path

    vlm = get_vlm(args)
    option_ids = vlm.option_token_ids(n_options) if n_options else None
    scorer = ClassScorer(vlm, args.label_set, option_ids) if uses_model(selector) else None
    base = {"selector": args.selector, "k": args.k, "window_sec": args.window_sec,
            "frames_per_min": 60 * args.k / args.window_sec, "n_candidates": args.n_candidates,
            "model": args.model, "model_revision": args.model_revision, "quant": args.quant,
            "prompt_version": PROMPT_VERSION, "label_set": args.label_set,
            "selector_key": key, "scheme": "A"}
    vf, t0, n_done, last_print = None, time.time(), 0, 0.0
    with open(out_path, "a") as fout:
        for i in range(0, len(jobs), args.batch_size):
            chunk = jobs[i:i + args.batch_size]
            batch, info = [], []
            for v, s, e in chunk:
                if vf is None or vf.meta["video_id"] != v:
                    if vf is not None:
                        vf.close()
                    vf = VideoFrames(args.cache_dir, v)
                cand = window_candidates(vf, s, e, args.n_candidates)
                frames = vf.get_many(cand)
                cid = frame_cache_id(cand, vf.meta)
                wid = f"v{v}_W{args.window_sec}_s{s}"
                idx, sel = select_cached(selector, key, args.cache_dir, wid, frames, args.k,
                                         query, cid, scorer)
                batch.append(([Image.fromarray(frames[j]) for j in idx],
                              build_prompt(len(idx), args.label_set)))
                info.append((wid, v, s, e, cand, idx, sel, cid))
            outs, probs, latency, _ = vlm.generate(batch, option_ids)
            for raw, pr, (wid, v, s, e, cand, idx, sel, cid) in zip(outs, probs, info):
                pred = parse_output(raw, args.label_set)
                append_jsonl(fout, {
                    "clip_id": wid, "video_id": int(v), "start_sec": int(s), "end_sec": int(e),
                    **base, "n_window_candidates": len(cand), "frame_cache_id": cid,
                    "selected_indices": idx, "selected_frame_numbers": [cand[j] for j in idx],
                    "raw_output": raw, "pred_class_id": pred, "valid": pred is not None,
                    "probs": pr, "latency_sec": round(latency, 4), **sel})
            n_done += len(chunk)
            if time.time() - last_print > 30 or n_done == len(jobs):
                last_print = time.time()
                el = last_print - t0
                print(f"  {n_done}/{len(jobs)} windows  {el / n_done:.2f}s each (wall), "
                      f"~{el / n_done * (len(jobs) - n_done) / 60:.0f} min left", flush=True)
    if vf is not None:
        vf.close()
    return out_path


if __name__ == "__main__":
    run(get_args())
