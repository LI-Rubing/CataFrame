"""Common interface of all frame selectors."""
from typing import Protocol

import numpy as np


class FrameSelector(Protocol):
    name: str

    def select(self, frames: list[np.ndarray], k: int) -> list[int]:
        """
        frames: all candidate frames of one clip (RGB, HxWx3, uint8), in temporal order
        k:      number of frames to select
        returns indices into `frames`, length k, sorted ascending, no duplicates
                (if len(frames) < k, return all indices)

        A selector sees only the pixels: never labels, phase names, or the clip's
        position in the video.
        """
        ...


def check_selection(idx, n_frames: int, k: int) -> list[int]:
    """Validate a selector's output (called by run.py for every clip)."""
    idx = [int(i) for i in idx]
    expected = min(k, n_frames)
    if len(idx) != expected:
        raise ValueError(f"selector returned {len(idx)} indices, expected {expected}")
    if len(set(idx)) != len(idx):
        raise ValueError(f"duplicate indices: {idx}")
    if idx != sorted(idx):
        raise ValueError(f"indices not sorted: {idx}")
    if idx and (idx[0] < 0 or idx[-1] >= n_frames):
        raise ValueError(f"index out of range [0, {n_frames}): {idx}")
    return idx
