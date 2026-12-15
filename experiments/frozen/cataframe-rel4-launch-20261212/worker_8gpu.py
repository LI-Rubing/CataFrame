#!/usr/bin/env python3
"""Single-GPU worker for the unified 8-GPU CataFrame val10 32B selector benchmark.

Claims atomic JSON job files from queue_pending/ -> queue_running/ -> queue_done/ (or queue_failed/).
Loads Qwen3-VL-32B-Instruct once on its assigned GPU, runs the requested selector (no GT ever read),
executes deterministic BF16 whole-video 10-phase inference (v2 prompt), and dynamically enqueues
an exact actual-K uniform control job whenever a selector returns fewer unique frames than target K.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, "@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212")
import run_whole_video_v2 as rwv
import run_val10_sota_selectors_v2 as rsel
import selectors_impl as si

VAL_DIR = Path("@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212")
Q32_PATH = "@@CATAFRAME_MODEL_PATH@@"
PHASE_OPTIONS = [f"{pid}: {name} — {desc}" for pid, name, desc in rwv.PHASE_DEFINITIONS]


def write_status(status_path: Path, payload: dict):
    tmp = status_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(status_path)


def claim_next_job(pending_dir: Path, running_dir: Path, gpu_id: int) -> Path | None:
    for p in sorted(pending_dir.glob("*.json")):
        dst = running_dir / f"gpu{gpu_id}__{p.name}"
        try:
            os.rename(p, dst)
            return dst
        except FileNotFoundError:
            continue
        except OSError:
            continue
    return None


def select_frames_for_job(job: dict, frames_1fps: list[np.ndarray], meta: dict, work_root: Path):
    method = job["method"]
    vid = job["video_id"]
    k = job["target_k"]
    orig_indices = meta["frame_indices"]
    timestamps = meta["frame_timestamps_sec"]
    feat_root = work_root / "feature_cache" / f"vid_{vid}"

    if method == "ktv_stage1":
        pos, sdet = si.select_ktv_stage1(frames_1fps, k, feat_root / "dinov2.npy", device="cuda:0")
    elif method == "maxinfo_fast":
        pos, sdet = si.select_maxinfo_fast(frames_1fps, k, feat_root / "clip_l14_336.npy", device="cuda:0")
    elif method == "qca_hf_blip":
        pos, sdet = si.select_qca_hf_blip(frames_1fps, k, PHASE_OPTIONS, feat_root / "blip", device="cuda:0")
    elif method == "medr_reimpl":
        pos, sdet = si.select_medr_reimpl(frames_1fps, timestamps, k)
    elif method.startswith("uniform_match_"):
        n = len(frames_1fps)
        actual_k = min(k, n)
        if actual_k % 2 == 1 and actual_k > 2:
            actual_k -= 1
        raw = np.linspace(0, n - 1, num=actual_k)
        pos = sorted(set(int(round(x)) for x in raw))
        sdet = {"select_sec": 0.0, "matched_control_for": job.get("matched_for"), "returned_count": len(pos)}
    else:
        raise ValueError(f"Unknown method: {method}")

    # Enforce unique chronological order; do NOT silently pad if < target_k!
    pos = sorted(set(int(i) for i in pos if 0 <= int(i) < len(orig_indices)))
    f_orig = [int(orig_indices[p]) for p in pos]
    return pos, f_orig, sdet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_root", required=True)
    ap.add_argument("--physical_gpu", type=int, required=True)
    args = ap.parse_args()

    work_root = Path(args.work_root)
    pending_dir = work_root / "queue_pending"
    running_dir = work_root / "queue_running"
    done_dir = work_root / "queue_done"
    failed_dir = work_root / "queue_failed"
    status_path = work_root / f"worker_gpu{args.physical_gpu}.status.json"

    torch.set_num_threads(4)
    pid = os.getpid()
    cmd_str = " ".join(sys.argv)
    completed = 0
    failed = 0

    write_status(status_path, {
        "physical_gpu": args.physical_gpu, "pid": pid, "cmd": cmd_str,
        "state": "loading_32b", "current_job": None, "completed": 0, "failed": 0,
        "vram_allocated_gib": 0.0, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

    # Pre-check Qwen3-VL-32B load
    t_load = time.time()
    processor = AutoProcessor.from_pretrained(Q32_PATH)
    model = AutoModelForImageTextToText.from_pretrained(
        Q32_PATH, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa"
    ).eval()
    load_sec = round(time.time() - t_load, 2)
    vram_load = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)
    print(f"[GPU {args.physical_gpu} pid={pid}] Loaded Qwen3-VL-32B in {load_sec}s | vram={vram_load:.2f} GiB", flush=True)

    manifest = json.loads((VAL_DIR / "val10_manifest.json").read_text())
    vmap = {v["video_id"]: v for v in manifest["videos"]}

    idle_polls = 0
    while True:
        claimed = claim_next_job(pending_dir, running_dir, args.physical_gpu)
        if claimed is None:
            # Wait briefly in case another worker dynamically enqueues a matched-K uniform control
            if any(running_dir.glob("*.json")) and idle_polls < 60:
                idle_polls += 1
                write_status(status_path, {
                    "physical_gpu": args.physical_gpu, "pid": pid, "cmd": cmd_str,
                    "state": "waiting_peer_dynamic_jobs", "current_job": None,
                    "completed": completed, "failed": failed,
                    "vram_allocated_gib": round(torch.cuda.memory_allocated() / (1024 ** 3), 3),
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
                time.sleep(2)
                continue
            break

        idle_polls = 0
        job = json.loads(claimed.read_text())
        job_id = job["job_id"]
        method = job["method"]
        vid = int(job["video_id"])
        target_k = int(job["target_k"])

        out_dir = work_root / "results" / method
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"video_{vid}.json"

        write_status(status_path, {
            "physical_gpu": args.physical_gpu, "pid": pid, "cmd": cmd_str,
            "state": "running", "current_job": job_id, "method": method, "video_id": vid,
            "target_k": target_k, "completed": completed, "failed": failed,
            "vram_allocated_gib": round(torch.cuda.memory_allocated() / (1024 ** 3), 3),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

        try:
            v = vmap[vid]
            frames_1fps, meta = rsel.load_1fps_pool(vid)
            pos, f_orig, sel_details = select_frames_for_job(job, frames_1fps, meta, work_root)
            actual_k_selected = len(f_orig)

            # Decode exact selected frames (note: if odd, decode_specific_frames drops last 1 for temporal_patch_size=2)
            frames_rgb, info = rsel.decode_specific_frames(v["video_path"], f_orig, max_pixels=50176)
            actual_k_used = info["actual_num_frames"]

            # If a non-control method returned fewer frames than target_k, dynamically enqueue exact actual_k uniform control
            if (not method.startswith("uniform_match_")) and actual_k_used < target_k:
                ctrl_method = f"uniform_match_{method}"
                ctrl_job_id = f"{ctrl_method}__vid{vid}"
                ctrl_out = work_root / "results" / ctrl_method / f"video_{vid}.json"
                ctrl_pending = pending_dir / f"{ctrl_job_id}.json"
                if (not ctrl_out.exists()) and (not ctrl_pending.exists()):
                    ctrl_payload = {
                        "job_id": ctrl_job_id,
                        "method": ctrl_method,
                        "video_id": vid,
                        "target_k": actual_k_used,
                        "matched_for": f"{method}@vid{vid}(orig_target={target_k})",
                    }
                    tmp_c = pending_dir / f".tmp_{ctrl_job_id}.json"
                    tmp_c.write_text(json.dumps(ctrl_payload, indent=2) + "\n")
                    os.rename(tmp_c, ctrl_pending)
                    print(f"[GPU {args.physical_gpu}] Enqueued matched uniform control: {ctrl_job_id} (actual_k={actual_k_used} < {target_k})", flush=True)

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
            inputs = {k_: (val.to("cuda:0") if hasattr(val, "to") else val) for k_, val in inputs.items()}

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
                "job_id": job_id, "video_id": vid, "video_file": v["video_file"],
                "method": method, "duration_sec": info["duration_sec"],
                "target_k": target_k, "actual_k_selected": actual_k_selected, "actual_k_used": actual_k_used,
                "model": "Qwen/Qwen3-VL-32B-Instruct", "prompt_version": rwv.PROMPT_VERSION,
                "physical_gpu": args.physical_gpu, "worker_pid": pid,
                "provenance": si.METHOD_PROVENANCE.get(method, {"matched_for": job.get("matched_for")}),
                "selection_details": sel_details,
                "select_sec": sel_details.get("select_sec", 0.0),
                "sampling": info, "input_tokens": in_tok, "output_tokens": int(new_toks.shape[0]),
                "gen_sec": round(gen_sec, 3), "peak_allocated_gib": round(peak_gib, 3),
                "raw_response": raw_resp, "parse_error": parse_err,
                "segments": valid_segs, "invalid_segments": invalid_segs,
                "uncovered_intervals": uncov, "uncovered_total_sec": uncov_sec,
            }
            out_file.write_text(json.dumps(rec, indent=2) + "\n")
            os.rename(claimed, done_dir / f"{job_id}.json")
            completed += 1
            print(
                f"[GPU {args.physical_gpu} pid={pid}] DONE {job_id} | k={actual_k_used}/{target_k} "
                f"| sel={rec['select_sec']:.2f}s gen={gen_sec:.1f}s vram={peak_gib:.1f}GiB "
                f"| segs={len(valid_segs)} inv={len(invalid_segs)} uncov={uncov_sec:.1f}s",
                flush=True,
            )
            del inputs, out, frames_rgb
            torch.cuda.empty_cache()
        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            failed += 1
            err_rec = {"job": job, "physical_gpu": args.physical_gpu, "pid": pid, "error": str(exc), "traceback": tb}
            (failed_dir / f"{job_id}.error.json").write_text(json.dumps(err_rec, indent=2) + "\n")
            os.rename(claimed, failed_dir / f"{job_id}.json")
            print(f"[GPU {args.physical_gpu} pid={pid}] FAILED {job_id}: {exc}", flush=True)

    write_status(status_path, {
        "physical_gpu": args.physical_gpu, "pid": pid, "cmd": cmd_str,
        "state": "finished", "current_job": None, "completed": completed, "failed": failed,
        "vram_allocated_gib": round(torch.cuda.memory_allocated() / (1024 ** 3), 3),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    print(f"[GPU {args.physical_gpu} pid={pid}] EXIT completed={completed} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
