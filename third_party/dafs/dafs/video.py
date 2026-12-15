"""Original-frame indexing and lightweight video helpers."""

import math
from pathlib import Path
import numpy as np


def video_cache_key(path) -> tuple[str, int, int]:
    """Return a filesystem-aware cache key for a video path."""
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return (str(resolved), stat.st_mtime_ns, stat.st_size)


def video_info(path):
    from decord import VideoReader, cpu
    reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
    count, fps = len(reader), float(reader.get_avg_fps())
    if count < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video metadata: {path}")
    return count, fps


def uniform_frames(total_frames, num_frames):
    if total_frames < 1 or num_frames < 1:
        raise ValueError("Frame counts must be positive")
    if total_frames <= num_frames:
        return list(range(total_frames))
    return np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()


def normalize_options(options):
    if isinstance(options, str) or not options:
        raise ValueError("options must be a nonempty sequence of strings")
    normalized = []
    for index, option in enumerate(options):
        option = str(option).strip()
        if not option:
            raise ValueError("Options cannot be empty")
        label = chr(ord("A") + index)
        if len(option) >= 2 and option[0].isalpha() and option[1] in ".、)":
            normalized.append(option)
        else:
            normalized.append(f"{label}. {option}")
    if len({opt[0] for opt in normalized}) != len(normalized):
        raise ValueError("Option labels must be unique")
    return normalized


def midpoint_sampler(max_frames_used: int):
    import numpy as np

    def sample_indices(metadata, **_kwargs):
        total = int(metadata.total_num_frames)
        if total < 1:
            raise ValueError(f"Invalid total_num_frames: {total}")
        max_used = max(1, int(max_frames_used))
        if total <= max_used:
            return np.arange(total, dtype=int)
        if max_used == 1:
            return np.array([0], dtype=int)
        max_frame = total - 1
        seg_size = float(max_frame) / max_used
        return np.array([int(seg_size / 2 + round(seg_size * idx)) for idx in range(max_used)], dtype=int)

    return sample_indices
