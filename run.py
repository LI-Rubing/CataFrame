"""[5]+[6]+[7] Select frames, run the VLM, parse outputs, append results to JSONL.

    python run.py --split val --selector uniform --k 4 --clip_len 10 --limit 20
    python run.py --split test --selector uniform --k 4 --clip_len 10 \
        --model Qwen/Qwen3-VL-8B-Instruct
    python run.py --split test --text_only

Results: results/{split}/{selector}_k{K}_len{L}[_{label_set}][_{list_tag}]_{model_short}.jsonl
(L = 'phase' for whole phase segments, --clip_len 0). One line per clip, written as soon as
the clip is done. Re-running skips clip_ids already in the file.
Frames must have been cached with extract_frames.py first.

Each record also stores (label sets with at most 9 classes, e.g. rel4; otherwise null):
  probs     probability of each answer option, in prompt order (softmax over the option tokens
            at the first generated position)
  cf_probs  the same for a content-free input (k grey images, same prompt), used by evaluate.py
            to correct the model's bias towards some classes (Zhao et al., ICML 2021).

Selectors that ask the model while selecting (uses_model, see frame_selectors/scorer.py) also
store select_model_calls / select_model_images; their select_sec includes that model time.
The oracle also stores select_details: whether any single scored frame alone is classified
correctly, and the highest probability of the true class.

Two variants of the input (experiment 1, reference rows; the selected frames are unchanged):
  --position_hint  the prompt says where the clip lies in the surgery ("covers 31% to 56%"),
                   H5 of the plan. Also works with --text_only (position alone, no frames).
  --as_video       the K frames go in as one video with timestamps (seconds from the start of
                   the clip) through Qwen3-VL's video path, instead of K separate images.
The selector is stored as e.g. "uniform+pos" / "uniform+video" and the file is named
uniform-pos_k4_... / uniform-video_k4_...; their grey-image calibration is computed per clip,
because the prompt (or the timestamps) differ between clips.
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from PIL import Image

from common import (clips_path, frame_dir, is_cached, len_tag, list_suffix, load_results,
                    model_short, parse_args, seed_everything)
from frame_selectors import check_selection, get_selector, selector_key, uses_label, uses_model
from frame_selectors.scorer import ClassScorer
from label_sets import class_ids
from prompts import (QUESTIONS, build_prompt, build_query, build_text_only_prompt, prompt_version,
                     n_scored_options, parse_output)


def variant(args) -> str:
    """'' for the default input, else '+pos', '+video' or '+pos+video'."""
    return (("+pos" if getattr(args, "position_hint", False) else "")
            + ("+video" if getattr(args, "as_video", False) else ""))


def result_path(args) -> str:
    L = len_tag(args.clip_len)
    ms = model_short(args.model, args.quant)
    sx = list_suffix(args.label_set, args.list_tag)
    vt = variant(args).replace("+", "-")
    name = (f"textonly{vt}_len{L}{sx}_{ms}" if args.text_only
            else f"{args.selector}{vt}_k{args.k}_len{L}{sx}_{ms}")
    return os.path.join(args.results_dir, args.split, name + ".jsonl")


def end_cut_line(path: str):
    """If a crash cut the last line, end it so that the next record starts on its own line."""
    if os.path.exists(path):
        with open(path, "rb+") as f:
            data = f.read()
            if data and not data.endswith(b"\n"):
                f.write(b"\n")


def read_frame_meta(directory: str) -> dict:
    """meta.json of one clip, plus `frame_cache_id`: a hash of how its frames were extracted.

    Identical extraction settings give the same id on every machine and after re-extraction.
    """
    with open(os.path.join(directory, "meta.json")) as f:
        meta = json.load(f)
    # jpeg_quality is missing from caches made before it was recorded (always 90 then)
    settings = [meta["frame_numbers"], meta["cache_size"], meta.get("jpeg_quality", 90)]
    meta["frame_cache_id"] = hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:8]
    return meta


def load_frames(cache_dir: str, clip_id: str):
    d = frame_dir(cache_dir, clip_id)
    meta = read_frame_meta(d)
    frames = [np.asarray(Image.open(os.path.join(d, f"{i:05d}.jpg")).convert("RGB"))
              for i in range(meta["n_frames"])]
    return frames, meta


def select_cached(selector, key, cache_dir, clip_id, frames, k, query, frame_cache_id,
                  scorer=None, label=None):
    """Reuse a selection only for the same selector, query and candidate frames.

    label (0-based position of the true class in the prompt) is passed only to selectors
    with uses_label (the oracle upper bound, analysis only).

    Returns (indices, info): info holds select_sec and, for selectors that use the model,
    select_model_calls and select_model_images.
    """
    path = os.path.join(cache_dir, "selections", selector.name, key, f"k{k}", clip_id + ".json")
    if os.path.exists(path):
        with open(path) as f:
            r = json.load(f)
        if r.get("frame_cache_id") == frame_cache_id:
            info = {n: r.get(n) for n in ("select_sec", "select_model_calls",
                                          "select_model_images", "select_details")}
            return check_selection(r["indices"], len(frames), k), info
    if uses_model(selector):
        scorer.reset()
        extra = {"label": label} if uses_label(selector) else {}
        t0 = time.perf_counter()
        idx = selector.select(frames, k, query=query, scorer=scorer, **extra)
        info = {"select_sec": round(time.perf_counter() - t0, 6),
                "select_model_calls": scorer.calls, "select_model_images": scorer.images}
        details = getattr(selector, "last_details", None)
        if details and "any_correct" in details:  # the oracle's bottleneck check
            info["select_details"] = {"any_correct": details["any_correct"],
                                      "max_true_prob": max(details["true_probs"])}
    else:
        t0 = time.perf_counter()
        idx = selector.select(frames, k, query=query)
        info = {"select_sec": round(time.perf_counter() - t0, 6),
                "select_model_calls": None, "select_model_images": None}
    idx = check_selection(idx, len(frames), k)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"  # never leave a half-written cache file
    with open(tmp, "w") as f:
        json.dump({"indices": idx, **info, "frame_cache_id": frame_cache_id}, f)
    os.replace(tmp, path)
    return idx, info


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--selector", default="uniform")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--clip_len", type=float, default=10,
                   help="seconds; 0 = whole phase segments (see make_clips.py)")
    p.add_argument("--label_set", default="all10", help="all10 | rel4 (see label_sets.py)")
    p.add_argument("--list_tag", default="", help="which clip list, e.g. n100 (see README)")
    p.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--model_revision", default=None, help="pin checkpoint revision")
    p.add_argument("--quant", default="none", choices=["none", "4bit", "8bit"])
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--max_new_tokens", type=int, default=10)
    p.add_argument("--limit", type=int, default=None, help="only the first N clips")
    p.add_argument("--text_only", action="store_true",
                   help="no images; the model is called once and its answer used for all clips")
    p.add_argument("--position_hint", action="store_true",
                   help="tell the model where the clip lies in the surgery (H5; see above)")
    p.add_argument("--as_video", action="store_true",
                   help="give the K frames as one video with timestamps (see above)")
    p.add_argument("--meta_dir", default="meta")
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--seed", type=int, default=42)
    return parse_args(p, argv)


def load_vlm(args):
    from vlm import VLM  # imported late: torch is not needed for --help or resume checks
    return VLM(args.model, args.quant, args.max_new_tokens, revision=args.model_revision)


def run(args, get_vlm=load_vlm):
    """Run one setting. get_vlm(args) returns the model (sweep.py shares one between settings)."""
    seed_everything(args.seed)
    clips = pd.read_csv(clips_path(args.meta_dir, args.split, args.clip_len, args.label_set,
                                   args.list_tag))
    if "class_id" not in clips:  # clip lists made before label sets existed (all10)
        clips["class_id"] = clips["phase_id"]
    # what the model is asked (prompts.QUESTIONS); lists from make_clips.py --context say
    # "majority", older lists have no column and use the original question
    questions = set(clips["question"]) if "question" in clips else {"single"}
    if len(questions) != 1 or not questions <= set(QUESTIONS):
        raise SystemExit(f"clip list has unknown or mixed questions {sorted(questions)}")
    question = questions.pop()
    if args.limit:
        clips = clips.head(args.limit)
    out_path = result_path(args)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = load_results(out_path)
    versions = {r.get("prompt_version") for r in done.values()}
    pv = prompt_version(question, args.position_hint)
    if args.as_video and args.text_only:
        raise SystemExit("--as_video needs frames; it cannot be combined with --text_only")
    videos = pd.read_csv(os.path.join(args.meta_dir, "videos.csv")).set_index("video_id")

    def position(c):
        n = int(videos.loc[int(c.video_id), "n_frames"])
        return (int(c.start_frame) / n, (int(c.end_frame) + 1) / n)
    if versions - {pv}:
        print(f"WARNING: {out_path} contains prompt versions {versions}, current is "
              f"{pv}. Delete/rename the file to start fresh.")
    if done and {r.get("model_revision") for r in done.values()} != {args.model_revision}:
        raise SystemExit(f"{out_path} uses another checkpoint revision; choose a fresh results directory")
    n_options = n_scored_options(args.label_set)
    if n_options and any(r.get("probs") is None for r in done.values()):
        raise SystemExit(f"{out_path} was made before class probabilities were saved. Rename or "
                         f"delete that file, then run again.")
    selector = query = key = None
    if not args.text_only:
        selector = get_selector(args.selector)
        query = build_query(args.label_set)
        if uses_model(selector) and not n_options:
            raise SystemExit(f"selector {args.selector!r} asks the model for class "
                             f"probabilities, which needs a label set with at most 9 classes "
                             f"(e.g. rel4), not {args.label_set!r}")
        key = selector_key(selector, query, {"model": args.model, "quant": args.quant,
                                             "model_revision": args.model_revision, "prompt_version": pv})
        if done and {r.get("selector_key") for r in done.values()} != {key}:
            raise SystemExit(
                f"{out_path} was made with a different version of selector {args.selector!r} "
                f"(its code or the prompt descriptions changed since). Rename or delete that "
                f"file, then run again.")
        for clip_id in set(clips.clip_id).intersection(done):
            if not is_cached(args.cache_dir, clip_id):
                continue
            meta = read_frame_meta(frame_dir(args.cache_dir, clip_id))
            if done[clip_id].get("frame_cache_id") != meta["frame_cache_id"]:
                raise SystemExit(f"{out_path} was made with other candidate frames (e.g. "
                                 f"{clip_id}). Rename or delete that file, then run again.")
    todo = clips[~clips.clip_id.isin(done)]
    print(f"{out_path}\n  {len(clips)} clips, {len(clips) - len(todo)} done, {len(todo)} to run")
    if todo.empty:
        return

    if not args.text_only:
        missing = [c for c in todo.clip_id if not is_cached(args.cache_dir, c)]
        if missing:
            raise SystemExit(f"{len(missing)} clips have no cached frames (e.g. {missing[0]}); "
                             f"run extract_frames.py first")

    vlm = get_vlm(args)
    option_ids = vlm.option_token_ids(n_options) if n_options else None
    base = {"selector": ("text_only" if args.text_only else args.selector) + variant(args),
            "as_video": bool(args.as_video), "position_hint": bool(args.position_hint),
            "k": 0 if args.text_only else args.k, "clip_len_sec": args.clip_len,
            "model": args.model, "model_revision": args.model_revision,
            "quant": args.quant, "prompt_version": pv,
            "label_set": args.label_set, "list_tag": args.list_tag, "selector_key": key}

    def record(c, raw, probs, latency, idx=None, frame_numbers=None, sel_info=None,
               frame_cache_id=None, cf_probs=None):
        sel_info = sel_info or {}
        pred = parse_output(raw, args.label_set)
        return {"clip_id": c.clip_id, "video_id": int(c.video_id), "phase_id": int(c.phase_id),
                "class_id": int(c.class_id),
                **base, "selected_indices": idx or [], "selected_frame_numbers": frame_numbers or [],
                "frame_cache_id": frame_cache_id,
                "raw_output": raw, "pred_class_id": pred, "valid": pred is not None,
                "probs": probs, "cf_probs": cf_probs,
                "latency_sec": round(latency, 4), "select_sec": sel_info.get("select_sec"),
                "select_model_calls": sel_info.get("select_model_calls"),
                "select_model_images": sel_info.get("select_model_images"),
                "select_details": sel_info.get("select_details")}

    n_written, t_start = 0, time.time()
    end_cut_line(out_path)
    with open(out_path, "a") as fout:
        def write(rec):
            nonlocal n_written
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_written += 1

        if args.text_only and args.position_hint:
            # the position differs between clips -> one call per clip
            for i, c in enumerate(todo.itertuples(index=False), 1):
                outs, probs, latency, _ = vlm.generate(
                    [([], build_text_only_prompt(args.label_set, question, position(c)))],
                    option_ids)
                write(record(c, outs[0], probs[0], latency))
                print(f"\r  {i}/{len(todo)}", end="", flush=True)
            print()
        elif args.text_only:
            # identical input for every clip -> one call, same answer for all clips
            outs, probs, latency, _ = vlm.generate(
                [([], build_text_only_prompt(args.label_set, question))], option_ids)
            print(f"  text-only answer: {outs[0]!r} -> class {parse_output(outs[0], args.label_set)}")
            for c in todo.itertuples(index=False):
                write(record(c, outs[0], probs[0], latency))
        else:
            prompt = build_prompt(args.k, args.label_set, question)
            per_clip = args.position_hint or args.as_video  # input differs between clips
            rows = list(todo.itertuples(index=False))
            cf_probs = None
            scorer = (ClassScorer(vlm, args.label_set, option_ids, question=question)
                      if uses_model(selector) else None)
            size = Image.open(os.path.join(frame_dir(args.cache_dir, rows[0].clip_id),
                                           "00000.jpg")).size
            grey = [Image.new("RGB", size, (128, 128, 128))] * args.k
            if option_ids and not per_clip:
                cf_probs = vlm.generate([(grey, prompt)], option_ids)[1][0]
                print("  content-free probabilities: "
                      + " ".join(f"{i}:{q:.3f}" for i, q in enumerate(cf_probs, 1)))

            def model_input(c, images, frame_numbers):
                text = (build_prompt(args.k, args.label_set, question, position(c))
                        if args.position_hint else prompt)
                if not args.as_video:
                    return (images, text)
                fps = float(videos.loc[int(c.video_id), "fps"])
                return (images, text, [(f - int(c.start_frame)) / fps for f in frame_numbers])

            ids = class_ids(args.label_set)
            bs = args.batch_size
            i = 0
            while i < len(rows):
                chunk = rows[i:i + bs]
                batch, sel = [], []
                for c in chunk:
                    frames, meta = load_frames(args.cache_dir, c.clip_id)
                    idx, sec = select_cached(selector, key, args.cache_dir, c.clip_id, frames,
                                             args.k, query, meta["frame_cache_id"], scorer,
                                             label=ids.index(int(c.class_id)))
                    fn = [meta["frame_numbers"][j] for j in idx]
                    sel.append((idx, fn, sec, meta["frame_cache_id"]))
                    batch.append(model_input(c, [Image.fromarray(frames[j]) for j in idx], fn))
                outs, probs, latency, used_bs = vlm.generate(batch, option_ids)
                if used_bs < bs:
                    bs = used_bs  # stay at the smaller batch size after an OOM
                cfs = [cf_probs] * len(chunk)
                if option_ids and per_clip:  # same prompt / timestamps, grey frames
                    cfs = vlm.generate([model_input(c, grey, fn) for c, (_, fn, _, _)
                                        in zip(chunk, sel)], option_ids)[1]
                for c, raw, pr, (idx, fn, sec, frame_id), cf in zip(chunk, outs, probs, sel, cfs):
                    write(record(c, raw, pr, latency, idx, fn, sec, frame_id, cf))
                i += len(chunk)
                el = time.time() - t_start
                print(f"\r  {i}/{len(rows)}  last={outs[-1]!r:<8} {el / i:.2f}s/clip (wall)",
                      end="", flush=True)
            print()

    recs = list(load_results(out_path).values())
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
    run(get_args())
