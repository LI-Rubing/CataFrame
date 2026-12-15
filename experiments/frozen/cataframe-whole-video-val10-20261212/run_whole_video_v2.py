#!/usr/bin/env python3
"""Whole-video 10-phase recognition baseline with frozen Qwen3-VL-8B-Instruct.

Uses the official Qwen3-VL video processor interface (with explicit timestamp
encoding via video_metadata, do_sample_frames=False, min_pixels/max_pixels
controlled per frame). No GT labels are ever passed to the model or used to
crop/edit/correct outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
PROMPT_VERSION = "whole_video_10phase_v2"

PHASE_DEFINITIONS = [
    (1, "Incision", "Creating the main and side-port corneal incisions with a surgical knife/keratome."),
    (2, "Viscous agent injection", "Injecting ophthalmic viscoelastic device (OVD) into the anterior chamber via a cannula."),
    (3, "Rhexis", "Continuous curvilinear capsulorhexis: tearing a circular opening in the anterior lens capsule using forceps or cystotome."),
    (4, "Hydrodissection", "Injecting balanced salt solution under the anterior capsule rim via a flat cannula to separate the cortex/nucleus from the capsule."),
    (5, "Phacoemulsification", "Emulsifying and aspirating the cataractous lens nucleus using the ultrasonic phaco handpiece (often with a second chopper/manipulator)."),
    (6, "Irrigation and aspiration", "Removing residual cortical lens material from the capsular bag using an irrigation/aspiration (I/A) handpiece."),
    (7, "Capsule polishing", "Gently polishing/cleaning the posterior or anterior capsule to remove remaining lens epithelial cells or fine cortical strands."),
    (8, "Lens implant setting-up", "Injecting and unfolding the foldable intraocular lens (IOL) into the capsular bag and positioning its haptics."),
    (9, "Viscous agent removal", "Aspirating the remaining viscoelastic substance (OVD) from the anterior chamber and behind the IOL using the I/A handpiece."),
    (10, "Tonifying and antibiotics", "Hydrating the corneal incisions to seal them, restoring intraocular pressure/tone, and/or administering intracameral antibiotics."),
]


def build_prompt(duration_sec: float) -> str:
    phase_lines = "\n".join(
        f"  {pid}: {name} — {desc}" for pid, name, desc in PHASE_DEFINITIONS
    )
    return (
        f"You are analyzing a complete cataract surgery video of total duration {duration_sec:.2f} seconds.\n"
        "Identify all surgical phases across the ENTIRE video timeline from 0.00s to "
        f"{duration_sec:.2f}s using the following 10 Cataract-101 phase IDs:\n"
        f"{phase_lines}\n\n"
        "Important rules:\n"
        "- A phase may appear more than once (repeated), may be absent (skipped), or may revert to an earlier phase (non-monotonic).\n"
        "- Intervals should be in chronological order with start_sec < end_sec within [0.00, "
        f"{duration_sec:.2f}].\n"
        "- If parts of the video are unlabeled/idle/outside the 10 surgical phases, you may leave gaps or omit them; do not invent phases not visible.\n"
        "- Output ONLY a single valid JSON object (no markdown fences, no extra prose).\n"
        "- The JSON object must contain a single top-level key \"segments\" whose value is an array of segment objects.\n"
        "- Each segment object must contain:\n"
        "  - \"phase_id\": integer from the 10 phase IDs listed above;\n"
        "  - \"start_sec\" and \"end_sec\": numeric timestamps in seconds on the video timeline, estimated from visual video evidence."
    )


def sample_video_frames(video_path: str, target_fps: float, max_frames: int, max_pixels_per_frame: int):
    """Uniformly sample frames across the ENTIRE video at target_fps, capped at max_frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = total_frames / native_fps

        n_desired = int(round(duration_sec * target_fps))
        n_desired = max(2, min(n_desired, max_frames, total_frames))
        if n_desired % 2 == 1:
            n_desired = n_desired - 1 if n_desired > 2 else 2

        raw_indices = np.linspace(0, total_frames - 1, num=n_desired)
        frame_indices = sorted(set(int(round(x)) for x in raw_indices))
        if len(frame_indices) % 2 == 1 and len(frame_indices) > 2:
            frame_indices = frame_indices[:-1]

        scale = math.sqrt(max_pixels_per_frame / float(native_w * native_h))
        scale = min(scale, 1.0)
        tgt_w = max(32, (int(native_w * scale) // 32) * 32)
        tgt_h = max(32, (int(native_h * scale) // 32) * 32)
        while tgt_w * tgt_h > max_pixels_per_frame and tgt_w > 32:
            tgt_w -= 32
        while tgt_w * tgt_h > max_pixels_per_frame and tgt_h > 32:
            tgt_h -= 32

        wanted = set(frame_indices)
        decoded = {}
        idx = 0
        max_wanted = frame_indices[-1]
        while idx <= max_wanted:
            if idx in wanted:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Failed decoding frame {idx} of {video_path}")
                if frame.shape[1] != tgt_w or frame.shape[0] != tgt_h:
                    frame = cv2.resize(frame, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA)
                decoded[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                if not cap.grab():
                    break
            idx += 1

        final_indices = [i for i in frame_indices if i in decoded]
        if len(final_indices) % 2 == 1 and len(final_indices) > 2:
            final_indices = final_indices[:-1]
        frames_rgb = np.stack([decoded[i] for i in final_indices], axis=0)
        timestamps_sec = [round(i / native_fps, 4) for i in final_indices]
        eff_fps = len(final_indices) / duration_sec if duration_sec > 0 else target_fps

        info = {
            "native_fps": native_fps,
            "native_total_frames": total_frames,
            "native_resolution": [native_w, native_h],
            "duration_sec": round(duration_sec, 4),
            "target_fps": target_fps,
            "max_frames": max_frames,
            "max_pixels_per_frame": max_pixels_per_frame,
            "actual_num_frames": len(final_indices),
            "effective_fps": round(eff_fps, 6),
            "resized_resolution": [tgt_w, tgt_h],
            "resized_pixels_per_frame": tgt_w * tgt_h,
            "frame_indices": final_indices,
            "frame_timestamps_sec": timestamps_sec,
        }
        return frames_rgb, info
    finally:
        cap.release()


def parse_segments(raw_text: str, duration_sec: float):
    """Parse JSON segments from raw model output without modifying/filling with GT."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    obj = None
    parse_error = None
    try:
        obj = json.loads(text)
    except Exception as e1:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception as e2:
                parse_error = f"json_decode_error: {e2}"
        else:
            parse_error = f"no_json_object_found: {e1}"

    if obj is None:
        return [], [], parse_error

    raw_list = obj.get("segments") if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
    if not isinstance(raw_list, list):
        return [], [], "missing_or_nonlist_segments"

    valid = []
    invalid = []
    for item in raw_list:
        if not isinstance(item, dict):
            invalid.append({"raw": item, "reason": "not_a_dict"})
            continue
        pid = item.get("phase_id")
        s = item.get("start_sec")
        e = item.get("end_sec")
        try:
            pid_i = int(pid)
            s_f = float(s)
            e_f = float(e)
        except Exception:
            invalid.append({"raw": item, "reason": "non_numeric_fields"})
            continue
        if pid_i < 1 or pid_i > 10:
            invalid.append({"raw": item, "reason": "phase_id_out_of_range"})
            continue
        if not (math.isfinite(s_f) and math.isfinite(e_f)) or e_f <= s_f:
            invalid.append({"raw": item, "reason": "invalid_interval_order"})
            continue
        if e_f < 0.0 or s_f > duration_sec:
            invalid.append({"raw": item, "reason": "completely_outside_video"})
            continue
        clamped_s = max(0.0, s_f)
        clamped_e = min(duration_sec, e_f)
        valid.append({
            "phase_id": pid_i,
            "start_sec": round(clamped_s, 4),
            "end_sec": round(clamped_e, 4),
            "raw_start_sec": s_f,
            "raw_end_sec": e_f,
            "was_clamped": (clamped_s != s_f or clamped_e != e_f),
        })
    return valid, invalid, None


def compute_uncovered_intervals(segments, duration_sec: float):
    if not segments:
        return [[0.0, round(duration_sec, 4)]]
    intervals = sorted((s["start_sec"], s["end_sec"]) for s in segments)
    merged = []
    for s, e in intervals:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    gaps = []
    cur = 0.0
    for s, e in merged:
        if s > cur + 1e-6:
            gaps.append([round(cur, 4), round(s, 4)])
        cur = max(cur, e)
    if cur < duration_sec - 1e-6:
        gaps.append([round(cur, 4), round(duration_sec, 4)])
    return gaps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--target_fps", type=float, default=1.0)
    p.add_argument("--max_frames", type=int, default=1024)
    p.add_argument("--max_pixels", type=int, default=50176)
    p.add_argument("--max_new_tokens", type=int, default=4096)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--video_ids", nargs="*", type=int, default=None)
    args = p.parse_args()

    assert platform.system() == "Linux", "Must run on Linux GPU host"
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert "H20" in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
    assert transformers.__version__ == "5.5.4", transformers.__version__

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_video_dir = out_dir / "per_video"
    per_video_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(Path(args.manifest).read_text())
    videos = manifest["videos"]
    if args.video_ids:
        wanted = set(args.video_ids)
        videos = [v for v in videos if v["video_id"] in wanted]
    elif args.limit > 0:
        videos = videos[:args.limit]

    run_config = {
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "dtype": "bfloat16",
        "quant": "none",
        "prompt_version": PROMPT_VERSION,
        "target_fps": args.target_fps,
        "max_frames": args.max_frames,
        "max_pixels_per_frame": args.max_pixels,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": sys.version.split()[0],
        "pid": os.getpid(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "manifest_path": str(args.manifest),
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
    }
    cfg_path = out_dir / f"run_config_pid{os.getpid()}.json"
    cfg_path.write_text(json.dumps(run_config, indent=2) + "\n")
    print(f"RUN_CONFIG: {json.dumps(run_config)}", flush=True)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    ).eval()
    max_ctx = int(getattr(model.config.text_config, "max_position_embeddings", 262144))
    print(f"Loaded {MODEL_NAME}@{MODEL_REVISION} in {time.time()-t0:.1f}s | max_ctx={max_ctx} | vram_after_load={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    jsonl_path = out_dir / "predictions.jsonl"
    done_ids = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["video_id"])

    for idx_v, v in enumerate(videos, 1):
        vid = v["video_id"]
        if vid in done_ids:
            print(f"[{idx_v}/{len(videos)}] vid={vid} already done, skipping", flush=True)
            continue

        print(f"\n[{idx_v}/{len(videos)}] Processing vid={vid} ({v['video_file']}, dur={v['duration_sec']:.1f}s)...", flush=True)
        t_dec0 = time.time()
        frames_rgb, sample_info = sample_video_frames(
            v["video_path"],
            target_fps=args.target_fps,
            max_frames=args.max_frames,
            max_pixels_per_frame=args.max_pixels,
        )
        decode_sec = time.time() - t_dec0

        prompt = build_prompt(sample_info["duration_sec"])
        messages = [{
            "role": "user",
            "content": [
                {"type": "video", "video": frames_rgb},
                {"type": "text", "text": prompt},
            ],
        }]
        video_metadata = {
            "fps": sample_info["native_fps"],
            "total_num_frames": sample_info["native_total_frames"],
            "frames_indices": sample_info["frame_indices"],
            "duration": sample_info["duration_sec"],
        }

        t_prep0 = time.time()
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(
            text=[text],
            videos=[frames_rgb],
            video_metadata=[video_metadata],
            do_sample_frames=False,
            min_pixels=4096,
            max_pixels=args.max_pixels,
            return_tensors="pt",
        )
        input_tokens = int(inputs["input_ids"].shape[1])
        video_grid_thw = inputs["video_grid_thw"].tolist()
        if input_tokens + args.max_new_tokens > max_ctx:
            raise RuntimeError(
                f"Context overflow for vid={vid}: input_tokens={input_tokens} + max_new_tokens={args.max_new_tokens} > max_ctx={max_ctx}"
            )
        decoded_prefix = processor.tokenizer.decode(inputs["input_ids"][0][:80])
        has_timestamps = ("seconds>" in decoded_prefix)
        inputs = {k: (val.to("cuda:0") if hasattr(val, "to") else val) for k, val in inputs.items()}
        prep_sec = time.time() - t_prep0

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_gen0 = time.time()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                return_dict_in_generate=True,
            )
        torch.cuda.synchronize()
        gen_sec = time.time() - t_gen0
        peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_res_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)

        new_tokens = out.sequences[0, input_tokens:]
        output_tokens = int(new_tokens.shape[0])
        hit_max_new_tokens = (output_tokens >= args.max_new_tokens)
        raw_response = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)

        valid_segs, invalid_segs, parse_error = parse_segments(raw_response, sample_info["duration_sec"])
        uncovered = compute_uncovered_intervals(valid_segs, sample_info["duration_sec"])
        uncovered_sec = round(sum(e - s for s, e in uncovered), 4)

        record = {
            "video_id": vid,
            "video_file": v["video_file"],
            "stratum": v["stratum"],
            "surgeon": v["surgeon"],
            "experience": v["experience"],
            "duration_sec": sample_info["duration_sec"],
            "model": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "prompt_version": PROMPT_VERSION,
            "prompt": prompt,
            "sampling": sample_info,
            "video_grid_thw": video_grid_thw,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "max_new_tokens": args.max_new_tokens,
            "hit_max_new_tokens": hit_max_new_tokens,
            "has_timestamp_tokens": has_timestamps,
            "decoded_input_prefix_sample": decoded_prefix[:200],
            "decode_sec": round(decode_sec, 3),
            "prep_sec": round(prep_sec, 3),
            "gen_sec": round(gen_sec, 3),
            "total_sec": round(decode_sec + prep_sec + gen_sec, 3),
            "peak_allocated_gib": round(peak_alloc_gb, 3),
            "peak_reserved_gib": round(peak_res_gb, 3),
            "raw_response": raw_response,
            "parse_error": parse_error,
            "segments": valid_segs,
            "invalid_segments": invalid_segs,
            "uncovered_intervals": uncovered,
            "uncovered_total_sec": uncovered_sec,
        }

        (per_video_dir / f"video_{vid}.json").write_text(json.dumps(record, indent=2) + "\n")
        with jsonl_path.open("a") as jf:
            jf.write(json.dumps(record) + "\n")

        print(
            f"  DONE vid={vid} | frames={sample_info['actual_num_frames']} ({sample_info['resized_resolution']}) "
            f"| in_tok={input_tokens} out_tok={output_tokens} ts={has_timestamps} hit_max={hit_max_new_tokens} "
            f"| segs={len(valid_segs)} invalid={len(invalid_segs)} parse_err={parse_error} uncov={uncovered_sec:.1f}s "
            f"| gen={gen_sec:.1f}s peak_vram={peak_alloc_gb:.2f}GiB",
            flush=True,
        )

        del inputs, out, frames_rgb
        torch.cuda.empty_cache()

    print("ALL_REQUESTED_VIDEOS_DONE", flush=True)


if __name__ == "__main__":
    main()
