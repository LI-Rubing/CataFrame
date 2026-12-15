#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cataframe.config import Config
from cataframe.video import decode_selected
from cataframe.vlm import CataFrameVLM, build_prompt, parse_segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen greedy Qwen3-VL inference.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--video-path", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    args = parser.parse_args()
    config = Config.load(args.config)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    frames, decode_info = decode_selected(args.video_path, selection["frame_indices"])
    model = CataFrameVLM(config.model_path)
    prompt = build_prompt(decode_info["duration_sec"])
    inputs = model.processor_inputs(
        frames,
        {"fps": decode_info["native_fps"], "n_frames": decode_info["native_total_frames"], "duration_sec": decode_info["duration_sec"]},
        selection["frame_indices"],
        prompt,
    )
    result = model.generate(inputs, max_new_tokens=args.max_new_tokens)
    segments, invalid, parse_error = parse_segments(result["raw_text"], decode_info["duration_sec"])
    prediction = {
        "schema_version": "cataframe-clean-v1",
        "video_id": int(selection["video_id"]),
        "method": selection["method"],
        "video_path": str(args.video_path),
        "selection_path": str(args.selection),
        "model_path": str(config.model_path),
        "model": config.model_path.name,
        "dtype": "bfloat16",
        "greedy": True,
        "prompt": prompt,
        "sampling": decode_info,
        "segments": segments,
        "invalid_segments": invalid,
        "parse_error": str(parse_error) if parse_error else None,
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "peak_gib": result["peak_gib"],
        "read_gt": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(prediction, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
