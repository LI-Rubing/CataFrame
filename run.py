"""[5]+[6]+[7] Select frames, run the VLM, parse outputs, append results to JSONL.

    python run.py --split val --selector uniform --k 4 --clip_len 10 --limit 20
    python run.py --split test --selector uniform --k 4 --clip_len 10 \
        --model Qwen/Qwen3-VL-8B-Instruct
    python run.py --split test --text_only

Results: results/{split}/{selector}_k{K}_len{L}_{model_short}.jsonl (one line per clip,
written as soon as the clip is done). Re-running skips clip_ids already in the file.
Frames must have been cached with extract_frames.py first.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from PIL import Image

from common import (clips_path, fmt_num, frame_dir, is_cached, model_short, parse_args,
                    seed_everything)
from frame_selectors import check_selection, get_selector
from label_sets import suffix
from prompts import PROMPT_VERSION, build_prompt, build_text_only_prompt, parse_output


def result_path(args) -> str:
    L = fmt_num(args.clip_len)
    ms = model_short(args.model, args.quant)
    sx = suffix(args.label_set)
    name = (f"textonly_len{L}{sx}_{ms}" if args.text_only
            else f"{args.selector}_k{args.k}_len{L}{sx}_{ms}")
    return os.path.join(args.results_dir, args.split, name + ".jsonl")


def load_done(path: str) -> dict:
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut by a crash: ignore, it is redone
                    continue
                done[r["clip_id"]] = r
    return done


def load_frames(cache_dir: str, clip_id: str):
    d = frame_dir(cache_dir, clip_id)
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    frames = [np.asarray(Image.open(os.path.join(d, f"{i:05d}.jpg")).convert("RGB"))
              for i in range(meta["n_frames"])]
    return frames, meta


def select_cached(selector, cache_dir, clip_id, frames, k):
    """Run the selector, caching its output in cache/selections/{name}/k{k}/{clip_id}.json."""
    path = os.path.join(cache_dir, "selections", selector.name, f"k{k}", clip_id + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    idx = check_selection(selector.select(frames, k), len(frames), k)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(idx, f)
    return idx


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--selector", default="uniform")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--clip_len", type=float, default=10)
    p.add_argument("--label_set", default="all10", help="all10 | rel4 (see label_sets.py)")
    p.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--quant", default="none", choices=["none", "4bit", "8bit"])
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--max_new_tokens", type=int, default=10)
    p.add_argument("--limit", type=int, default=None, help="only the first N clips")
    p.add_argument("--text_only", action="store_true",
                   help="no images; the model is called once and its answer used for all clips")
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--seed", type=int, default=42)
    args = parse_args(p)
    seed_everything(args.seed)

    clips = pd.read_csv(clips_path(args.meta_dir, args.split, args.clip_len, args.label_set))
    if "class_id" not in clips:  # clip lists made before label sets existed (all10)
        clips["class_id"] = clips["phase_id"]
    if args.limit:
        clips = clips.head(args.limit)
    out_path = result_path(args)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = load_done(out_path)
    versions = {r.get("prompt_version") for r in done.values()}
    if versions - {PROMPT_VERSION}:
        print(f"WARNING: {out_path} contains prompt versions {versions}, current is "
              f"{PROMPT_VERSION}. Delete/rename the file to start fresh.")
    todo = clips[~clips.clip_id.isin(done)]
    print(f"{out_path}\n  {len(clips)} clips, {len(clips) - len(todo)} done, {len(todo)} to run")
    if todo.empty:
        return

    if not args.text_only:
        missing = [c for c in todo.clip_id if not is_cached(args.cache_dir, c)]
        if missing:
            raise SystemExit(f"{len(missing)} clips have no cached frames (e.g. {missing[0]}); "
                             f"run extract_frames.py first")
        selector = get_selector(args.selector)
        assert selector.name == args.selector, "selector.name must equal its SELECTORS key"

    from vlm import VLM  # imported late: torch is not needed for --help or resume checks
    vlm = VLM(args.model, args.quant, args.max_new_tokens)
    base = {"selector": "text_only" if args.text_only else args.selector,
            "k": 0 if args.text_only else args.k, "clip_len_sec": args.clip_len,
            "model": args.model, "quant": args.quant, "prompt_version": PROMPT_VERSION,
            "label_set": args.label_set}

    def record(c, raw, latency, idx=None, frame_numbers=None):
        pred = parse_output(raw, args.label_set)
        return {"clip_id": c.clip_id, "video_id": int(c.video_id), "phase_id": int(c.phase_id),
                "class_id": int(c.class_id),
                **base, "selected_indices": idx or [], "selected_frame_numbers": frame_numbers or [],
                "raw_output": raw, "pred_class_id": pred, "valid": pred is not None,
                "latency_sec": round(latency, 4)}

    n_written, t_start = 0, time.time()
    with open(out_path, "a") as fout:
        def write(rec):
            nonlocal n_written
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_written += 1

        if args.text_only:
            # identical input for every clip -> one call, same answer for all clips
            outs, latency, _ = vlm.generate([([], build_text_only_prompt(args.label_set))])
            print(f"  text-only answer: {outs[0]!r} -> class {parse_output(outs[0], args.label_set)}")
            for c in todo.itertuples(index=False):
                write(record(c, outs[0], latency))
        else:
            prompt = build_prompt(args.k, args.label_set)
            rows = list(todo.itertuples(index=False))
            bs = args.batch_size
            i = 0
            while i < len(rows):
                chunk = rows[i:i + bs]
                batch, sel = [], []
                for c in chunk:
                    frames, meta = load_frames(args.cache_dir, c.clip_id)
                    idx = select_cached(selector, args.cache_dir, c.clip_id, frames, args.k)
                    sel.append((idx, [meta["frame_numbers"][j] for j in idx]))
                    batch.append(([Image.fromarray(frames[j]) for j in idx], prompt))
                outs, latency, used_bs = vlm.generate(batch)
                if used_bs < bs:
                    bs = used_bs  # stay at the smaller batch size after an OOM
                for c, raw, (idx, fn) in zip(chunk, outs, sel):
                    write(record(c, raw, latency, idx, fn))
                i += len(chunk)
                el = time.time() - t_start
                print(f"\r  {i}/{len(rows)}  last={outs[-1]!r:<8} {el / i:.2f}s/clip (wall)",
                      end="", flush=True)
            print()

    recs = list(load_done(out_path).values())
    recs = [r for r in recs if r["clip_id"] in set(clips.clip_id)]
    lat = np.mean([r["latency_sec"] for r in recs])
    acc = np.mean([r["pred_class_id"] == r["class_id"] for r in recs])
    inv = np.mean([not r["valid"] for r in recs])
    print(f"  wrote {n_written} records in {time.time() - t_start:.0f}s")
    print(f"  {len(recs)} clips: accuracy={acc:.3f} invalid={inv:.3f} "
          f"mean model latency={lat:.3f}s/clip")
    if not args.text_only:
        print(f"  estimate: 1000 clips ≈ {lat * 1000 / 60:.1f} min of model time "
              f"(this GPU/model/K; excluding loading)")


if __name__ == "__main__":
    main()
