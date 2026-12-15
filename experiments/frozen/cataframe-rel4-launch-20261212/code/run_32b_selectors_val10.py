#!/usr/bin/env python3
"""Run Qwen3-VL-32B-Instruct (v2 prompt) on val10 at matched 0.25 fps budget across selectors:
  - dafs_upstream (reusing cached selections)
  - focus_blip_hf (reusing cached selections)
  - blip_topk_hf  (reusing cached selections)
  - surg_adaptive (training-free surgical-structure selector: bounded-gap + DINOv2 change + sharpness)
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, "@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-rel4-32b-20261212/code")
import run_whole_video_v2 as rwv
import run_val10_sota_selectors_v2 as rsel

VAL_DIR = Path("@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212")
SOTA_DIR = VAL_DIR / "sota_selectors_budget025"
Q32_PATH = "@@CATAFRAME_MODEL_PATH@@"
DINO_NAME = "facebook/dinov2-small"
DINO_REV = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def compute_sharpness_and_glare(frames_rgb: list[np.ndarray]) -> np.ndarray:
    """Per-frame clarity score: Laplacian variance penalized by severe overexposure."""
    scores = []
    for f in frames_rgb:
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        overexp = float((gray >= 245).mean())
        scores.append(lap_var * max(0.2, 1.0 - 1.5 * overexp))
    arr = np.asarray(scores, dtype=np.float64)
    lo, hi = np.percentile(arr, 5), np.percentile(arr, 95)
    if hi > lo + 1e-9:
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    else:
        arr = np.ones_like(arr) * 0.5
    return arr


@torch.inference_mode()
def extract_dinov2_embeddings(frames_rgb: list[np.ndarray], proc, model, batch_size: int = 32) -> np.ndarray:
    vecs = []
    for start in range(0, len(frames_rgb), batch_size):
        imgs = [Image.fromarray(f) for f in frames_rgb[start : start + batch_size]]
        inputs = proc(images=imgs, return_tensors="pt").to(device="cuda:0", dtype=torch.float16)
        emb = model(**inputs).last_hidden_state[:, 0].float()
        emb = torch.nn.functional.normalize(emb, dim=-1)
        vecs.append(emb.cpu().numpy())
    return np.concatenate(vecs, axis=0)


def select_surg_adaptive(frames_rgb: list[np.ndarray], k: int, dino_proc, dino_model) -> list[int]:
    """Training-free surgical-structure frame selector on 1 fps candidate pool.

    1. Bounded-gap skeleton: ~50% of budget K placed uniformly (guarantees zero phase blind spots).
    2. Change-rate allocation: remaining ~50% of budget K greedily placed at peaks of
       DINOv2 temporal change (cosine distance between adjacent frames + 2s delta) to
       densify instrument swaps and short/repeated phases.
    3. Local sharpness refinement: within +-1 frame of each skeleton anchor (without colliding),
       pick the sharpest frame to avoid motion blur / defocus / glare.
    """
    n = len(frames_rgb)
    if k >= n:
        return list(range(n))

    sharp = compute_sharpness_and_glare(frames_rgb)
    emb = extract_dinov2_embeddings(frames_rgb, dino_proc, dino_model)

    # Temporal change score: max of 1s and 2s cosine distance
    d1 = np.zeros(n, dtype=np.float64)
    d1[1:] = 1.0 - np.sum(emb[1:] * emb[:-1], axis=1)
    d2 = np.zeros(n, dtype=np.float64)
    if n > 2:
        d2[2:] = 1.0 - np.sum(emb[2:] * emb[:-2], axis=1)
    change = np.maximum(d1, 0.7 * d2)
    # Mild local smoothing (kernel [0.2, 0.6, 0.2]) + sharpness tie-break
    change_s = change.copy()
    if n > 2:
        change_s[1:-1] = 0.2 * change[:-2] + 0.6 * change[1:-1] + 0.2 * change[2:]

    # Step 1: Bounded-gap skeleton (~50% of K, always including near-start and near-end)
    n_skel = max(4, k // 2)
    raw_anchors = [int(round(x)) for x in np.linspace(0, n - 1, num=n_skel)]
    selected_set = set()
    skel_refined = []
    for a in raw_anchors:
        # Local +-1s sharpness refinement without colliding
        cands = [j for j in (a - 1, a, a + 1) if 0 <= j < n and j not in selected_set]
        if not cands:
            continue
        best = max(cands, key=lambda j: sharp[j])
        selected_set.add(best)
        skel_refined.append(best)

    # Step 2: Allocate remaining K - len(selected_set) slots to highest change-rate frames
    # Combine change score with a small clarity preference so blurry transition spikes are avoided
    c_max = float(np.max(change_s)) + 1e-9
    priority = (change_s / c_max) + 0.15 * sharp

    remaining = k - len(selected_set)
    # Greedy selection: prefer unselected frames with highest priority, with soft local suppression
    # so we don't pack 10 consecutive frames into one single spike while starving other transitions
    scores = priority.copy()
    for idx in selected_set:
        scores[idx] = -1e9
        if idx - 1 >= 0:
            scores[idx - 1] *= 0.85
        if idx + 1 < n:
            scores[idx + 1] *= 0.85

    for _ in range(remaining):
        best = int(np.argmax(scores))
        if scores[best] < -1e8:
            break
        selected_set.add(best)
        scores[best] = -1e9
        if best - 1 >= 0 and scores[best - 1] > -1e8:
            scores[best - 1] *= 0.75
        if best + 1 < n and scores[best + 1] > -1e8:
            scores[best + 1] *= 0.75

    out = sorted(selected_set)
    if len(out) % 2 == 1 and len(out) > 2:
        out = out[:-1]
    return out


def main():
    manifest = json.loads((VAL_DIR / "val10_manifest.json").read_text())
    ref025 = {
        json.loads(l)["video_id"]: json.loads(l)["sampling"]["actual_num_frames"]
        for l in (VAL_DIR / "run_v2_fps0.25" / "predictions.jsonl").read_text().splitlines()
        if l.strip()
    }

    # Stage 1: Compute surg_adaptive selections on all 10 val10 videos
    surg_file = SOTA_DIR / "selections_surg_adaptive.json"
    if not surg_file.exists():
        print("=== STAGE 1: Computing surg_adaptive selections (DINOv2 + Sharpness + Bounded-Gap) ===", flush=True)
        dino_proc = AutoImageProcessor.from_pretrained(DINO_NAME, revision=DINO_REV)
        dino_model = AutoModel.from_pretrained(DINO_NAME, revision=DINO_REV).to(device="cuda:0", dtype=torch.float16).eval()
        surg_out = {}
        for v in manifest["videos"]:
            vid = v["video_id"]
            k = ref025[vid]
            frames_1fps, meta = rsel.load_1fps_pool(vid)
            orig_idx = meta["frame_indices"]
            fps = meta["native_fps"]
            t0 = time.time()
            pos = select_surg_adaptive(frames_1fps, k, dino_proc, dino_model)
            sel_sec = time.time() - t0
            f_orig = [orig_idx[p] for p in pos]
            surg_out[str(vid)] = {
                "video_id": vid, "k_budget": k, "select_sec": round(sel_sec, 3),
                "pool_positions": pos, "frame_indices": f_orig,
                "frame_timestamps_sec": [round(i / fps, 4) for i in f_orig],
            }
            print(f"  SURG_ADAPTIVE vid={vid} k={k} -> {len(f_orig)} frames in {sel_sec:.2f}s | range=[{f_orig[0]/fps:.1f}s..{f_orig[-1]/fps:.1f}s]", flush=True)
        surg_file.write_text(json.dumps(surg_out, indent=2) + "\n")
        del dino_proc, dino_model
        gc.collect()
        torch.cuda.empty_cache()

    sel_cache = {
        "dafs_upstream": json.loads((SOTA_DIR / "selections_dafs_upstream.json").read_text()),
        "focus_blip_hf": json.loads((SOTA_DIR / "selections_focus_blip_hf.json").read_text()),
        "blip_topk_hf": json.loads((SOTA_DIR / "selections_blip_topk_hf.json").read_text()),
        "surg_adaptive": json.loads(surg_file.read_text()),
    }

    # Stage 2: Load Qwen3-VL-32B-Instruct once and run all 4 methods on val10
    print("\n=== STAGE 2: Loading Qwen3-VL-32B-Instruct (BF16) ===", flush=True)
    t_load = time.time()
    processor = AutoProcessor.from_pretrained(Q32_PATH)
    model = AutoModelForImageTextToText.from_pretrained(
        Q32_PATH, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    ).eval()
    print(f"Loaded Qwen3-VL-32B in {time.time()-t_load:.1f}s | vram={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    out_root = VAL_DIR / "sota_selectors_32b_budget025"
    out_root.mkdir(parents=True, exist_ok=True)

    for method in ("surg_adaptive", "dafs_upstream", "focus_blip_hf", "blip_topk_hf"):
        mdir = out_root / f"pred_{method}"
        mdir.mkdir(parents=True, exist_ok=True)
        jl = mdir / "predictions.jsonl"
        done = set()
        if jl.exists():
            for l in jl.read_text().splitlines():
                if l.strip():
                    done.add(json.loads(l)["video_id"])
        print(f"\n--- Running 32B on {method} ---", flush=True)
        for v in manifest["videos"]:
            vid = v["video_id"]
            if vid in done:
                continue
            srec = sel_cache[method][str(vid)]
            frames_rgb, info = rsel.decode_specific_frames(v["video_path"], srec["frame_indices"], max_pixels=50176)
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
                "duration_sec": info["duration_sec"], "model": "Qwen/Qwen3-VL-32B-Instruct",
                "prompt_version": rwv.PROMPT_VERSION, "sampling": info,
                "select_sec": srec["select_sec"],
                "input_tokens": in_tok, "output_tokens": int(new_toks.shape[0]),
                "gen_sec": round(gen_sec, 3), "peak_allocated_gib": round(peak_gib, 3),
                "raw_response": raw_resp, "parse_error": parse_err,
                "segments": valid_segs, "invalid_segments": invalid_segs,
                "uncovered_intervals": uncov, "uncovered_total_sec": uncov_sec,
            }
            with jl.open("a") as jf:
                jf.write(json.dumps(rec) + "\n")
            print(f"  32B {method:13s} vid={vid} | frms={info['actual_num_frames']:3d} tok={in_tok:5d} segs={len(valid_segs):2d} inv={len(invalid_segs)} uncov={uncov_sec:5.1f}s gen={gen_sec:4.1f}s vram={peak_gib:.1f}GiB", flush=True)
            del inputs, out, frames_rgb
            torch.cuda.empty_cache()

    print("ALL_32B_SELECTORS_DONE", flush=True)


if __name__ == "__main__":
    main()
