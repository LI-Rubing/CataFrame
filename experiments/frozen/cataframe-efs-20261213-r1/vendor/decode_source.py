#!/usr/bin/env python3
"""Whole-video val10 selector failure-mode study at matched 0.25 fps frame budget.

Compares general long-video SOTA selectors on the 10 full val10 surgical videos:
  - dafs_upstream: Official DAFS (Qwen3-VL-2B-Instruct, duration-budgeted 384 candidates)
  - focus_blip_hf: Pinned FOCUS core with HF BLIP-ITM-large-coco scorer (adaptation)
  - blip_topk_hf:  Full-pool HF BLIP-ITM-large-coco Top-K (adaptation)

For each selector and each of the 10 full videos:
  1. Selects exactly K = target_0.25fps frame count (even, matching run_v2_fps0.25).
  2. Records exact selected frame indices, timestamps, selection latency, and score stats.
  3. Feeds the selected frames (with exact original timestamps via video_metadata) into
     frozen Qwen3-VL-8B-Instruct (v2 prompt, BF16, deterministic decoding) for end-to-end
     whole-video 10-phase prediction.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, "@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-rel4-32b-20261212/code")
sys.path.insert(0, "@@CATAFRAME_RUNS_ROOT@@/cataframe-full-benchmark-20261212/workspace/Tools/DAFS-upstream")
sys.path.insert(0, "@@CATAFRAME_CODE_ROOT@@")

import run_whole_video_v2 as rwv
from dafs import DAFS
from frame_selectors.focus_adapter import BlipScorer, BlipTopKAdapter, FocusBlipAdapter

VAL_DIR = Path("@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212")
Q2_PATH = "@@CATAFRAME_RUNS_ROOT@@/cataframe-selector-pilot-v2-20261212/hope_models/huggingface.co/Qwen/Qwen3-VL-2B-Instruct"

DAFS_QUESTION = (
    "Identify all surgical phases and phase transitions across this entire cataract surgery video."
)
PHASE_OPTIONS = [
    f"{pid}: {name} — {desc}" for pid, name, desc in rwv.PHASE_DEFINITIONS
]


def decode_specific_frames(video_path: str, frame_indices: list[int], max_pixels: int = 50176):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = total_frames / native_fps

        scale = min(math.sqrt(max_pixels / float(native_w * native_h)), 1.0)
        tgt_w = max(32, (int(native_w * scale) // 32) * 32)
        tgt_h = max(32, (int(native_h * scale) // 32) * 32)
        while tgt_w * tgt_h > max_pixels and tgt_w > 32:
            tgt_w -= 32
        while tgt_w * tgt_h > max_pixels and tgt_h > 32:
            tgt_h -= 32

        sorted_idx = sorted(set(int(i) for i in frame_indices if 0 <= int(i) < total_frames))
        if len(sorted_idx) % 2 == 1 and len(sorted_idx) > 2:
            sorted_idx = sorted_idx[:-1]
        wanted = set(sorted_idx)
        decoded = {}
        idx = 0
        max_w = sorted_idx[-1]
        while idx <= max_w:
            if idx in wanted:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Decode failed at frame {idx}")
                if frame.shape[1] != tgt_w or frame.shape[0] != tgt_h:
                    frame = cv2.resize(frame, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA)
                decoded[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                if not cap.grab():
                    break
            idx += 1
        final_idx = [i for i in sorted_idx if i in decoded]
        if len(final_idx) % 2 == 1 and len(final_idx) > 2:
            final_idx = final_idx[:-1]
        frames_rgb = np.stack([decoded[i] for i in final_idx], axis=0)
        info = {
            "native_fps": native_fps,
            "native_total_frames": total_frames,
            "native_resolution": [native_w, native_h],
            "duration_sec": round(duration_sec, 4),
            "actual_num_frames": len(final_idx),
            "resized_resolution": [tgt_w, tgt_h],
            "frame_indices": final_idx,
            "frame_timestamps_sec": [round(i / native_fps, 4) for i in final_idx],
        }
        return frames_rgb, info
    finally:
        cap.release()


def load_1fps_pool(vid: int):
    vdir = VAL_DIR / "exported_1fps_jpegs" / f"vid_{vid}"
    meta = json.loads((vdir / "meta.json").read_text())
    frames = [np.asarray(Image.open(vdir / f"{i:04d}.jpg").convert("RGB")) for i in range(meta["actual_num_frames"])]
    return frames, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=str(VAL_DIR / "sota_selectors_budget025"))
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((VAL_DIR / "val10_manifest.json").read_text())
    ref025 = {
        json.loads(l)["video_id"]: json.loads(l)["sampling"]["actual_num_frames"]
        for l in (VAL_DIR / "run_v2_fps0.25" / "predictions.jsonl").read_text().splitlines()
        if l.strip()
    }
    print("Matched 0.25fps budgets:", ref025, flush=True)

    # Stage 1: Run DAFS upstream on all 10 videos (uses Qwen3-VL-2B-Instruct)
    sel_cache = {}
    dafs_file = out_root / "selections_dafs_upstream.json"
    if not dafs_file.exists():
        print("\n=== STAGE 1: DAFS upstream (Qwen3-VL-2B-Instruct) ===", flush=True)
        # Load Qwen3-VL-2B-Instruct with SDPA (same as dafs_cached.py, no flash_attn required)
        from unittest.mock import patch
        _orig_from_pretrained = AutoModelForImageTextToText.from_pretrained
        def _sdpa_from_pretrained(*a, **kw):
            kw["attn_implementation"] = "sdpa"
            return _orig_from_pretrained(*a, **kw)
        with patch.object(AutoModelForImageTextToText, "from_pretrained", side_effect=_sdpa_from_pretrained):
            dafs = DAFS(model="Qwen/Qwen3-VL-2B-Instruct", device="cuda", model_path=Q2_PATH)
        dafs_out = {}
        for v in manifest["videos"]:
            vid = v["video_id"]
            k = ref025[vid]
            t0 = time.time()
            res = dafs.rank(v["video_path"], DAFS_QUESTION, PHASE_OPTIONS, num_frames=k)
            sel_sec = time.time() - t0
            idx = sorted(int(i) for i in res.frame_indices)
            fps = v["fps"]
            dafs_out[str(vid)] = {
                "video_id": vid, "k_budget": k, "select_sec": round(sel_sec, 3),
                "frame_indices": idx,
                "frame_timestamps_sec": [round(i / fps, 4) for i in idx],
                "candidate_count": len(res.candidate_indices) if hasattr(res, "candidate_indices") else None,
            }
            print(f"  DAFS vid={vid} k={k} -> got {len(idx)} frames in {sel_sec:.2f}s | range=[{idx[0]/fps:.1f}s..{idx[-1]/fps:.1f}s]", flush=True)
        dafs_file.write_text(json.dumps(dafs_out, indent=2) + "\n")
        del dafs
        gc.collect()
        torch.cuda.empty_cache()
    sel_cache["dafs_upstream"] = json.loads(dafs_file.read_text())

    # Stage 2: Run FOCUS-BLIP-HF and BLIP-TopK-HF on 1fps pool (same BLIP scorer)
    focus_file = out_root / "selections_focus_blip_hf.json"
    topk_file = out_root / "selections_blip_topk_hf.json"
    if not (focus_file.exists() and topk_file.exists()):
        print("\n=== STAGE 2: FOCUS-BLIP-HF & BLIP-TopK-HF (on 1fps pool) ===", flush=True)
        scorer = BlipScorer()
        focus_sel = FocusBlipAdapter(scorer)
        topk_sel = BlipTopKAdapter(scorer)
        focus_out, topk_out = {}, {}
        for v in manifest["videos"]:
            vid = v["video_id"]
            k = ref025[vid]
            frames_1fps, meta = load_1fps_pool(vid)
            orig_indices = meta["frame_indices"]
            fps = meta["native_fps"]

            focus_sel.fps = meta["effective_fps"]
            t0 = time.time()
            f_pos = sorted(int(i) for i in focus_sel.select(frames_1fps, k, query=PHASE_OPTIONS))
            f_sec = time.time() - t0
            f_orig = [orig_indices[p] for p in f_pos]
            focus_out[str(vid)] = {
                "video_id": vid, "k_budget": k, "select_sec": round(f_sec, 3),
                "pool_positions": f_pos, "frame_indices": f_orig,
                "frame_timestamps_sec": [round(i / fps, 4) for i in f_orig],
                "unique_scored": focus_sel.last_details.get("unique_scored_frames") if focus_sel.last_details else None,
            }
            print(f"  FOCUS vid={vid} k={k} -> {len(f_orig)} frames in {f_sec:.2f}s (scored {focus_out[str(vid)]['unique_scored']}/{len(frames_1fps)}) | range=[{f_orig[0]/fps:.1f}s..{f_orig[-1]/fps:.1f}s]", flush=True)

            t0 = time.time()
            t_pos = sorted(int(i) for i in topk_sel.select(frames_1fps, k, query=PHASE_OPTIONS))
            t_sec = time.time() - t0
            t_orig = [orig_indices[p] for p in t_pos]
            topk_out[str(vid)] = {
                "video_id": vid, "k_budget": k, "select_sec": round(t_sec, 3),
                "pool_positions": t_pos, "frame_indices": t_orig,
                "frame_timestamps_sec": [round(i / fps, 4) for i in t_orig],
                "unique_scored": topk_sel.last_details.get("unique_scored_frames") if topk_sel.last_details else None,
            }
            print(f"  TOPK  vid={vid} k={k} -> {len(t_orig)} frames in {t_sec:.2f}s | range=[{t_orig[0]/fps:.1f}s..{t_orig[-1]/fps:.1f}s]", flush=True)

        focus_file.write_text(json.dumps(focus_out, indent=2) + "\n")
        topk_file.write_text(json.dumps(topk_out, indent=2) + "\n")
        del scorer, focus_sel, topk_sel
        gc.collect()
        torch.cuda.empty_cache()
    sel_cache["focus_blip_hf"] = json.loads(focus_file.read_text())
    sel_cache["blip_topk_hf"] = json.loads(topk_file.read_text())

    # Stage 3: End-to-end inference with frozen Qwen3-VL-8B-Instruct (v2 prompt)
    print("\n=== STAGE 3: Frozen Qwen3-VL-8B-Instruct (v2) on selected frames ===", flush=True)
    processor = AutoProcessor.from_pretrained(rwv.MODEL_NAME, revision=rwv.MODEL_REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        rwv.MODEL_NAME, revision=rwv.MODEL_REVISION,
        dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
    ).eval()

    for method in ("dafs_upstream", "focus_blip_hf", "blip_topk_hf"):
        mdir = out_root / f"pred_{method}"
        mdir.mkdir(parents=True, exist_ok=True)
        jl = mdir / "predictions.jsonl"
        done = set()
        if jl.exists():
            for l in jl.read_text().splitlines():
                if l.strip():
                    done.add(json.loads(l)["video_id"])
        print(f"\n--- Running 8B on {method} ---", flush=True)
        for v in manifest["videos"]:
            vid = v["video_id"]
            if vid in done:
                continue
            srec = sel_cache[method][str(vid)]
            frames_rgb, info = decode_specific_frames(v["video_path"], srec["frame_indices"], max_pixels=50176)
            prompt = rwv.build_prompt(info["duration_sec"])
            messages = [{
                "role": "user",
                "content": [
                    {"type": "video", "video": frames_rgb},
                    {"type": "text", "text": prompt},
                ],
            }]
            video_metadata = {
                "fps": info["native_fps"],
                "total_num_frames": info["native_total_frames"],
                "frames_indices": info["frame_indices"],
                "duration": info["duration_sec"],
            }
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(
                text=[text], videos=[frames_rgb], video_metadata=[video_metadata],
                do_sample_frames=False, min_pixels=4096, max_pixels=50176, return_tensors="pt",
            )
            in_tok = int(inputs["input_ids"].shape[1])
            inputs = {k: (val.to("cuda:0") if hasattr(val, "to") else val) for k, val in inputs.items()}
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            with torch.inference_mode():
                out = model.generate(
                    **inputs, max_new_tokens=4096, do_sample=False,
                    temperature=None, top_p=None, top_k=None, return_dict_in_generate=True,
                )
            torch.cuda.synchronize()
            gen_sec = time.time() - t0
            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
            new_toks = out.sequences[0, in_tok:]
            raw_resp = processor.tokenizer.decode(new_toks, skip_special_tokens=True)
            valid_segs, invalid_segs, parse_err = rwv.parse_segments(raw_resp, info["duration_sec"])
            uncov = rwv.compute_uncovered_intervals(valid_segs, info["duration_sec"])
            uncov_sec = round(sum(e - s for s, e in uncov), 4)
            rec = {
                "video_id": vid, "video_file": v["video_file"], "method": method,
                "duration_sec": info["duration_sec"], "model": rwv.MODEL_NAME,
                "model_revision": rwv.MODEL_REVISION, "prompt_version": rwv.PROMPT_VERSION,
                "sampling": info, "select_sec": srec["select_sec"],
                "input_tokens": in_tok, "output_tokens": int(new_toks.shape[0]),
                "gen_sec": round(gen_sec, 3), "peak_allocated_gib": round(peak_gib, 3),
                "raw_response": raw_resp, "parse_error": parse_err,
                "segments": valid_segs, "invalid_segments": invalid_segs,
                "uncovered_intervals": uncov, "uncovered_total_sec": uncov_sec,
            }
            with jl.open("a") as jf:
                jf.write(json.dumps(rec) + "\n")
            print(f"  {method} vid={vid} | frms={info['actual_num_frames']} tok={in_tok} segs={len(valid_segs)} inv={len(invalid_segs)} uncov={uncov_sec:.1f}s gen={gen_sec:.1f}s", flush=True)
            del inputs, out, frames_rgb
            torch.cuda.empty_cache()

    print("ALL_VAL10_SOTA_SELECTORS_DONE", flush=True)


if __name__ == "__main__":
    main()
