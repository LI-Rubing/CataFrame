"""Common interface of all frame selectors."""
from typing import Protocol

import numpy as np


class FrameSelector(Protocol):
    name: str

    def select(self, frames: list[np.ndarray], k: int,
               query: list[str] | None = None) -> list[int]:
        """Return k sorted distinct indices. No labels, and do not modify frames."""
        ...


def uses_model(selector) -> bool:
    return bool(getattr(selector, "uses_model", False))


def check_selection(idx, n_frames: int, k: int) -> list[int]:
    """Validate a selector's output (called by run.py for every clip)."""
    idx = list(idx)
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
           for i in idx):
        raise ValueError(f"indices must be integers: {idx!r}")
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
