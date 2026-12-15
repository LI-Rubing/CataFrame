#!/usr/bin/env python3
"""Run whole-video 10-phase baseline v2 on val10 via local Responses API gateway (4136).

Uses the exact same 1 fps [256, 192] frame sequences and v2 prompt as Qwen3-VL-8B run_v2,
passing each frame as an input_image with explicit timestamp text prefix.
Never logs auth tokens or modifies gateway configuration.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path("@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212")


def parse_segments(raw_text: str, duration_sec: float):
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
    valid, invalid = [], []
    for item in raw_list:
        if not isinstance(item, dict):
            invalid.append({"raw": item, "reason": "not_a_dict"})
            continue
        try:
            pid_i = int(item.get("phase_id"))
            s_f = float(item.get("start_sec"))
            e_f = float(item.get("end_sec"))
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
        cs, ce = max(0.0, s_f), min(duration_sec, e_f)
        valid.append({
            "phase_id": pid_i, "start_sec": round(cs, 4), "end_sec": round(ce, 4),
            "raw_start_sec": s_f, "raw_end_sec": e_f, "was_clamped": (cs != s_f or ce != e_f),
        })
    return valid, invalid, None


def compute_uncovered(segments, duration_sec: float):
    if not segments:
        return [[0.0, round(duration_sec, 4)]]
    intervals = sorted((s["start_sec"], s["end_sec"]) for s in segments)
    merged = []
    for s, e in intervals:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    gaps, cur = [], 0.0
    for s, e in merged:
        if s > cur + 1e-6:
            gaps.append([round(cur, 4), round(s, 4)])
        cur = max(cur, e)
    if cur < duration_sec - 1e-6:
        gaps.append([round(cur, 4), round(duration_sec, 4)])
    return gaps


def extract_output_text(resp_obj: dict) -> str:
    if isinstance(resp_obj.get("output_text"), str) and resp_obj["output_text"].strip():
        return resp_obj["output_text"]
    parts = []
    for item in resp_obj.get("output", []) or []:
        if item.get("type") == "message":
            for c in item.get("content", []) or []:
                if c.get("type") in ("output_text", "text") and isinstance(c.get("text"), str):
                    parts.append(c["text"])
    return "\n".join(parts)


def run_one(vid: int, model: str, base_url: str, token: str, out_dir: Path, timeout_sec: int, max_output_tokens: int, reasoning_effort: str):
    vdir = BASE / "exported_1fps_jpegs" / f"vid_{vid}"
    meta = json.loads((vdir / "meta.json").read_text())
    n_frames = meta["actual_num_frames"]
    timestamps = meta["frame_timestamps_sec"]

    content = []
    for i in range(n_frames):
        jpg_bytes = (vdir / f"{i:04d}.jpg").read_bytes()
        b64 = base64.b64encode(jpg_bytes).decode("ascii")
        content.append({"type": "input_text", "text": f"<t={timestamps[i]:.2f}s>"})
        content.append({
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{b64}",
            "detail": "low",
        })
    content.append({"type": "input_text", "text": meta["prompt_v2"]})

    payload = {
        "model": model,
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": max_output_tokens,
        "reasoning": {"effort": reasoning_effort},
        "stream": False,
    }
    body = json.dumps(payload).encode("utf-8")
    payload_mb = len(body) / (1024 * 1024)
    print(f"Sending vid={vid} ({n_frames} frames, payload={payload_mb:.2f} MB) -> {model} @ {base_url}/responses ...", flush=True)

    req = urllib.request.Request(
        f"{base_url}/responses",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    # Bypass system HTTP_PROXY for localhost loopback endpoint
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.time()
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            http_status = resp.status
            resp_raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        elapsed = time.time() - t0
        err_body = e.read().decode("utf-8", errors="replace")[:800]
        print(f"  HTTP ERROR vid={vid}: status={e.code} elapsed={elapsed:.1f}s body={err_body}", flush=True)
        return {"video_id": vid, "http_status": e.code, "elapsed_sec": round(elapsed, 2), "error": err_body}
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  EXC vid={vid}: {type(e).__name__}: {e} elapsed={elapsed:.1f}s", flush=True)
        return {"video_id": vid, "http_status": None, "elapsed_sec": round(elapsed, 2), "error": f"{type(e).__name__}: {e}"}

    elapsed = time.time() - t0
    resp_obj = json.loads(resp_raw)
    status = resp_obj.get("status")
    incomplete = resp_obj.get("incomplete_details")
    error_obj = resp_obj.get("error")
    usage = resp_obj.get("usage")
    raw_text = extract_output_text(resp_obj)
    valid_segs, invalid_segs, parse_err = parse_segments(raw_text, meta["duration_sec"])
    uncov = compute_uncovered(valid_segs, meta["duration_sec"])
    uncov_sec = round(sum(e - s for s, e in uncov), 4)

    record = {
        "video_id": vid,
        "video_file": meta["video_file"],
        "duration_sec": meta["duration_sec"],
        "model": model,
        "response_model": resp_obj.get("model"),
        "response_id": resp_obj.get("id"),
        "http_status": http_status,
        "terminal_status": status,
        "incomplete_details": incomplete,
        "error": error_obj,
        "usage": usage,
        "payload_mb": round(payload_mb, 3),
        "elapsed_sec": round(elapsed, 2),
        "n_frames": n_frames,
        "sampling": {k: meta[k] for k in ("native_fps", "native_total_frames", "duration_sec", "actual_num_frames", "resized_resolution")},
        "raw_response": raw_text,
        "parse_error": parse_err,
        "segments": valid_segs,
        "invalid_segments": invalid_segs,
        "uncovered_intervals": uncov,
        "uncovered_total_sec": uncov_sec,
    }
    (out_dir / "per_video").mkdir(parents=True, exist_ok=True)
    (out_dir / "per_video" / f"video_{vid}.json").write_text(json.dumps(record, indent=2) + "\n")
    with (out_dir / "predictions.jsonl").open("a") as jf:
        jf.write(json.dumps(record) + "\n")
    print(
        f"  DONE vid={vid} | http={http_status} status={status} resp_model={resp_obj.get('model')} "
        f"| elapsed={elapsed:.1f}s usage={usage} | segs={len(valid_segs)} invalid={len(invalid_segs)} "
        f"parse_err={parse_err} uncov={uncov_sec:.1f}s",
        flush=True,
    )
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-4-neon")
    ap.add_argument("--base_url", default="@@CATAFRAME_API_BASE@@")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--video_ids", nargs="*", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--max_output_tokens", type=int, default=4096)
    ap.add_argument("--reasoning_effort", default="medium")
    args = ap.parse_args()

    token = os.environ.get("CATAFRAME_API_KEY", "")
    assert token, "CATAFRAME_API_KEY is unset"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BASE / "val10_manifest.json").read_text())
    vids = args.video_ids if args.video_ids else [v["video_id"] for v in manifest["videos"]]

    done = set()
    jl = out_dir / "predictions.jsonl"
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["video_id"])

    for vid in vids:
        if vid in done:
            print(f"Skipping vid={vid} (already done)", flush=True)
            continue
        run_one(vid, args.model, args.base_url, token, out_dir, args.timeout, args.max_output_tokens, args.reasoning_effort)


if __name__ == "__main__":
    main()
