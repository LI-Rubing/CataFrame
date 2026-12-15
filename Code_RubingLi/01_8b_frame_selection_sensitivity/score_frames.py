"""Scheme B step 1: score every 1 fps frame on its own."""
import argparse
import os
import time

from PIL import Image

from common import load_results, seed_everything
from prompts import PROMPT_VERSION, build_prompt, n_scored_options, parse_output
from run import load_vlm
from timeline_common import (add_common_args, append_jsonl, load_timeline, my_videos,
                             result_file)
from video_frames import VideoFrames


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    return p.parse_args(argv)  # no configs/default.yaml: its clip defaults do not apply


def run(args, get_vlm=load_vlm):
    seed_everything(args.seed)
    tl = load_timeline(args.meta_dir, args.split)
    videos = my_videos(tl, args)
    out_path = result_file(args, "B_dense")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = load_results(out_path)
    if done and {r.get("prompt_version") for r in done.values()} != {PROMPT_VERSION}:
        raise SystemExit(f"{out_path} was made with another prompt version; rename or delete it.")
    if done and {r.get("model_revision") for r in done.values()} != {args.model_revision}:
        raise SystemExit(f"{out_path} uses another checkpoint revision; rename or delete it.")
    rows = tl[tl.video_id.isin(videos)]
    jobs = [(int(r.video_id), int(r.sec), int(r.frame)) for r in rows.itertuples()
            if f"v{r.video_id}_t{r.sec}" not in done]
    print(f"{out_path}\n  {len(videos)} videos, {len(rows)} frames, {len(jobs)} to run")
    if not jobs:
        return out_path

    vlm = get_vlm(args)
    n_options = n_scored_options(args.label_set)
    option_ids = vlm.option_token_ids(n_options) if n_options else None
    prompt = build_prompt(1, args.label_set)
    base = {"model": args.model, "model_revision": args.model_revision, "quant": args.quant,
            "prompt_version": PROMPT_VERSION, "label_set": args.label_set, "scheme": "B_dense"}
    vf, t0, n_done, last_print = None, time.time(), 0, 0.0
    with open(out_path, "a") as fout:
        for i in range(0, len(jobs), args.batch_size):
            chunk = jobs[i:i + args.batch_size]
            batch = []
            for v, sec, frame in chunk:
                if vf is None or vf.meta["video_id"] != v:
                    if vf is not None:
                        vf.close()
                    vf = VideoFrames(args.cache_dir, v)
                assert vf.middle_frame(sec) == frame
                batch.append(([Image.fromarray(vf.get(frame))], prompt))
            outs, probs, latency, _ = vlm.generate(batch, option_ids)
            for raw, pr, (v, sec, frame) in zip(outs, probs, chunk):
                pred = parse_output(raw, args.label_set)
                append_jsonl(fout, {"clip_id": f"v{v}_t{sec}", "video_id": v, "sec": sec,
                                    "frame": frame, **base, "raw_output": raw,
                                    "pred_class_id": pred, "valid": pred is not None,
                                    "probs": pr, "latency_sec": round(latency, 4)})
            n_done += len(chunk)
            if time.time() - last_print > 30 or n_done == len(jobs):
                last_print = time.time()
                el = last_print - t0
                print(f"  {n_done}/{len(jobs)} frames  {el / n_done:.3f}s each (wall), "
                      f"~{el / n_done * (len(jobs) - n_done) / 60:.0f} min left", flush=True)
    if vf is not None:
        vf.close()
    return out_path


if __name__ == "__main__":
    run(get_args())
