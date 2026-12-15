"""Video decoding utilities."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _target_resolution(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    scale = min(1.0, math.sqrt(max_pixels / float(width * height)))
    target_w = max(32, int(width * scale) // 32 * 32)
    target_h = max(32, int(height * scale) // 32 * 32)
    while target_w * target_h > max_pixels and target_w > 32:
        target_w -= 32
    while target_w * target_h > max_pixels and target_h > 32:
        target_h -= 32
    return target_w, target_h


def candidate_pool(video_path: str | Path, max_frames: int = 1024, max_pixels: int = 50176) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode an approximately 1 fps chronological candidate pool."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or total <= 0 or width <= 0 or height <= 0:
            raise RuntimeError("invalid video metadata")
        duration = total / fps
        count = max(2, min(int(round(duration)), max_frames, total))
        if count % 2:
            count = max(2, count - 1)
        raw = np.rint(np.linspace(0, total - 1, count)).astype(int)
        indices = sorted(set(int(x) for x in raw))
        if len(indices) % 2 and len(indices) > 2:
            indices = indices[:-1]
        target_w, target_h = _target_resolution(width, height, max_pixels)
        wanted = set(indices)
        decoded: dict[int, np.ndarray] = {}
        current = 0
        while current <= indices[-1]:
            if current in wanted:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"failed decoding frame {current}")
                if frame.shape[1] != target_w or frame.shape[0] != target_h:
                    frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                decoded[current] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            elif not cap.grab():
                break
            current += 1
        final_indices = [i for i in indices if i in decoded]
        if len(final_indices) % 2 and len(final_indices) > 2:
            final_indices = final_indices[:-1]
        frames = np.stack([decoded[i] for i in final_indices], axis=0)
        info = {
            "native_fps": fps,
            "native_total_frames": total,
            "native_resolution": [width, height],
            "duration_sec": duration,
            "max_frames": max_frames,
            "max_pixels_per_frame": max_pixels,
            "actual_num_frames": len(final_indices),
            "resized_resolution": [target_w, target_h],
            "frame_indices": final_indices,
            "frame_timestamps_sec": [i / fps for i in final_indices],
        }
        return frames, info
    finally:
        cap.release()


def decode_selected(video_path: str | Path, frame_indices: list[int], max_pixels: int = 50176) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode explicit source frames in chronological order."""
    indices = sorted(set(int(i) for i in frame_indices))
    if not indices:
        raise ValueError("frame_indices is empty")
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        target_w, target_h = _target_resolution(width, height, max_pixels)
        decoded: dict[int, np.ndarray] = {}
        current = 0
        while current <= indices[-1]:
            if current in set(indices):
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"failed decoding frame {current}")
                if frame.shape[1] != target_w or frame.shape[0] != target_h:
                    frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                decoded[current] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            elif not cap.grab():
                break
            current += 1
        missing = [i for i in indices if i not in decoded]
        if missing:
            raise RuntimeError(f"failed to decode frames: {missing}")
        frames = np.stack([decoded[i] for i in indices], axis=0)
        info = {
            "native_fps": fps,
            "native_total_frames": total,
            "native_resolution": [width, height],
            "actual_num_frames": len(indices),
            "resized_resolution": [target_w, target_h],
            "frame_indices": indices,
            "frame_timestamps_sec": [i / fps for i in indices],
        }
        return frames, info
    finally:
        cap.release()
