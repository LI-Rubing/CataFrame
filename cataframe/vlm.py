"""Qwen3-VL prompt, processing, and greedy inference."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

PHASE_DEFINITIONS = [
    (1, "Rhexis", "Continuous curvilinear capsulorhexis: tearing a circular opening in the anterior lens capsule using forceps or cystotome."),
    (2, "Phacoemulsification", "Emulsifying and aspirating the cataractous lens nucleus using the ultrasonic phaco handpiece (often with a second chopper/manipulator)."),
    (3, "Irrigation and aspiration", "Removing residual cortical lens material from the capsular bag using an irrigation/aspiration (I/A) handpiece, OR aspirating remaining viscoelastic substance (OVD) from the anterior chamber and behind the IOL using the I/A handpiece."),
    (4, "Lens implantation", "Injecting and unfolding the foldable intraocular lens (IOL) into the capsular bag and positioning its haptics."),
]


def build_prompt(duration_sec: float) -> str:
    phase_lines = "\n".join(f"  {pid}: {name} — {desc}" for pid, name, desc in PHASE_DEFINITIONS)
    return (
        f"You are analyzing a complete cataract surgery video of total duration {duration_sec:.2f} seconds.\n"
        "Identify all occurrences of the four target surgical phases across the ENTIRE video timeline from 0.00s to "
        f"{duration_sec:.2f}s using the following 4 rel4 class IDs:\n{phase_lines}\n\n"
        "Important rules:\n"
        "- A phase may appear more than once (repeated), may be absent (skipped), or may revert to an earlier phase (non-monotonic).\n"
        "- Intervals should be in chronological order with start_sec < end_sec within [0.00, "
        f"{duration_sec:.2f}].\n"
        "- If parts of the video are unlabeled/idle/outside the four target surgical phases, you may leave gaps or omit them; do not invent phases not visible.\n"
        "- Output ONLY a single valid JSON object (no markdown fences, no extra prose).\n"
        '- The JSON object must contain a single top-level key "segments" whose value is an array of segment objects.\n'
        '- Each segment object must contain:\n'
        '  - "phase_id": integer from the 4 class IDs listed above;\n'
        '  - "start_sec" and "end_sec": numeric timestamps in seconds on the video timeline, estimated from visual video evidence.'
    )


def parse_segments(raw_text: str, duration_sec: float) -> tuple[list[dict], list[dict], Exception | None]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except Exception as error:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return [], [{"raw_text": raw_text}], error
        try:
            obj = json.loads(match.group())
        except Exception as nested:
            return [], [{"raw_text": raw_text}], nested
    if not isinstance(obj, dict) or "segments" not in obj or not isinstance(obj["segments"], list):
        return [], [{"raw_text": raw_text, "reason": "missing segments array"}], ValueError("invalid top-level object")
    valid: list[dict] = []
    invalid: list[dict] = []
    for item in obj["segments"]:
        try:
            phase = int(item["phase_id"])
            start = float(item["start_sec"])
            end = float(item["end_sec"])
            if phase not in {1, 2, 3, 4}:
                raise ValueError("phase_id outside rel4 classes")
            if not (0 <= start < end <= duration_sec):
                raise ValueError("invalid interval")
            valid.append({"phase_id": phase, "start_sec": start, "end_sec": end})
        except Exception as error:
            invalid.append({"item": item, "error": str(error)})
    return valid, invalid, None


class CataFrameVLM:
    """A loaded Qwen3-VL model and processor."""

    def __init__(self, model_path: str | Path, device: str = "cuda:0"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_path = Path(model_path)
        self.device = device
        self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map=device,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
            )
            .eval()
        )
        self.model.requires_grad_(False)

    def processor_inputs(self, frames: np.ndarray, video_metadata: dict[str, Any], frame_indices: list[int], prompt: str):
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": prompt}]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        metadata = {
            "fps": video_metadata["fps"],
            "total_num_frames": video_metadata["n_frames"],
            "frames_indices": frame_indices,
            "duration": video_metadata["duration_sec"],
        }
        return self.processor(
            text=[text],
            videos=[frames],
            video_metadata=[metadata],
            do_sample_frames=False,
            do_resize=False,
            min_pixels=4096,
            max_pixels=50176,
            return_tensors="pt",
        )

    def generate(self, inputs, max_new_tokens: int = 4096) -> dict[str, Any]:
        import torch

        with torch.inference_mode():
            input_token_count = int(inputs["input_ids"].shape[1])
            inputs = {key: (value.to(self.device) if hasattr(value, "to") else value) for key, value in inputs.items()}
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                return_dict_in_generate=True,
            )
            torch.cuda.synchronize()
            generated = output.sequences[0, input_token_count:]
            raw = self.processor.tokenizer.decode(generated, skip_special_tokens=True)
            return {
                "raw_text": raw,
                "input_tokens": input_token_count,
                "output_tokens": int(len(generated)),
                "peak_gib": float(torch.cuda.max_memory_allocated() / 2**30),
            }
