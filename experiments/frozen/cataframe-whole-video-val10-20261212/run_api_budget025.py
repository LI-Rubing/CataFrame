#!/usr/bin/env python3
"""Run gemini-4-neon on exported 0.25fps-budget keyframe sets for val10."""
from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path("@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212")
sys.path.insert(0, str(BASE))
from run_api_val10 import compute_uncovered, extract_output_text, parse_segments


def run_method(method: str, model: str = "gemini-4-neon", base_url: str = "@@CATAFRAME_API_BASE@@"):
    token = os.environ.get("CATAFRAME_API_KEY", "")
    assert token, "CATAFRAME_API_KEY is unset"

    out_dir = BASE / "api_gemini4_neon_budget025" / method
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "per_video").mkdir(exist_ok=True)
    jl = out_dir / "predictions.jsonl"

    done = set()
    if jl.exists():
        for line in jl.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["video_id"])

    manifest = json.loads((BASE / "val10_manifest.json").read_text())
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    print(f"\n========== METHOD: {method} ({model}) ==========", flush=True)
    for v in manifest["videos"]:
        vid = v["video_id"]
        if vid in done:
            print(f"  [skip] {method} vid={vid}", flush=True)
            continue
        vdir = BASE / "exported_budget025_jpegs" / method / f"vid_{vid}"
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
            "max_output_tokens": 8192,
            "reasoning": {"effort": "low"},
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        payload_mb = len(body) / (1024 * 1024)

        for attempt in range(1, 4):
            req = urllib.request.Request(
                f"{base_url}/responses",
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
                method="POST",
            )
            t0 = time.time()
            try:
                with opener.open(req, timeout=240) as resp:
                    http_status = resp.status
                    resp_raw = resp.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError as e:
                elapsed = time.time() - t0
                err_body = e.read().decode("utf-8", errors="replace")[:400]
                print(f"  HTTP {e.code} {method} vid={vid} att={attempt} ({elapsed:.1f}s): {err_body}", flush=True)
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(5 * attempt)
                    continue
                http_status, resp_raw = e.code, None
                break
            except Exception as e:
                elapsed = time.time() - t0
                print(f"  EXC {method} vid={vid} att={attempt} ({elapsed:.1f}s): {type(e).__name__}: {e}", flush=True)
                if attempt < 3:
                    time.sleep(5 * attempt)
                    continue
                http_status, resp_raw = None, None
                break

        elapsed = time.time() - t0
        if resp_raw is None:
            continue

        resp_obj = json.loads(resp_raw)
        raw_text = extract_output_text(resp_obj)
        valid_segs, invalid_segs, parse_err = parse_segments(raw_text, meta["duration_sec"])
        uncov = compute_uncovered(valid_segs, meta["duration_sec"])
        uncov_sec = round(sum(e - s for s, e in uncov), 4)
        rec = {
            "video_id": vid, "video_file": meta["video_file"], "method": method,
            "duration_sec": meta["duration_sec"], "model": model,
            "response_model": resp_obj.get("model"), "response_id": resp_obj.get("id"),
            "http_status": http_status, "terminal_status": resp_obj.get("status"),
            "incomplete_details": resp_obj.get("incomplete_details"),
            "usage": resp_obj.get("usage"), "payload_mb": round(payload_mb, 3),
            "elapsed_sec": round(elapsed, 2), "n_frames": n_frames,
            "sampling": {k: meta[k] for k in ("native_fps", "native_total_frames", "duration_sec", "actual_num_frames", "resized_resolution", "frame_indices", "frame_timestamps_sec")},
            "raw_response": raw_text, "parse_error": parse_err,
            "segments": valid_segs, "invalid_segments": invalid_segs,
            "uncovered_intervals": uncov, "uncovered_total_sec": uncov_sec,
        }
        (out_dir / "per_video" / f"video_{vid}.json").write_text(json.dumps(rec, indent=2) + "\n")
        with jl.open("a") as jf:
            jf.write(json.dumps(rec) + "\n")
        u = rec["usage"] or {}
        print(
            f"  DONE {method:13s} vid={vid} | frms={n_frames:3d} ({payload_mb:.2f}MB) "
            f"| in={u.get('input_tokens')} out={u.get('output_tokens')} {elapsed:.1f}s "
            f"| status={rec['terminal_status']} segs={len(valid_segs)} inv={len(invalid_segs)} uncov={uncov_sec:.1f}s",
            flush=True,
        )


def main():
    for m in ("uniform_025", "dafs_upstream", "focus_blip_hf"):
        run_method(m)
    print("\nALL_GEMINI_BUDGET025_DONE", flush=True)


if __name__ == "__main__":
    main()
