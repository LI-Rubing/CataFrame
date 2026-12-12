"""Common interface of all frame selectors."""
from typing import Protocol

import numpy as np


class FrameSelector(Protocol):
    name: str

    def select(self, frames: list[np.ndarray], k: int,
               query: list[str] | None = None) -> list[int]:
        """
        frames: all candidate frames of one clip (RGB, HxWx3, uint8), in temporal order.
                Do not modify them: the same arrays are sent to the VLM afterwards.
        k:      number of frames to select
        query:  the descriptions of ALL classes in the prompt (the same for every clip), for
                query-aware methods such as BOLT. It never says which class is correct.
                Other methods ignore it.
        returns indices into `frames`, length k, sorted ascending, no duplicates
                (if len(frames) < k, return all indices)

        A selector sees only the pixels and the query: never labels, the correct phase, or
        the clip's position in the video.

        Methods that ask the VLM (HypoKFS-style) set the class attribute `uses_model = True`
        and take one more argument, `scorer`: scorer.class_probs(list of frame lists) returns
        the model's class probabilities for any frames, with the experiment's prompt
        (frame_selectors/scorer.py). It never knows the correct class either. Its calls are
        counted and their time is part of the method's selection time.
        """
        ...


def uses_model(selector) -> bool:
    return bool(getattr(selector, "uses_model", False))


def uses_label(selector) -> bool:
    """The one exception to "never labels": the oracle upper bound (oracle.py).

    A selector with `uses_label = True` (and `uses_model = True`) also gets `label`, the 0-based
    position of the true class in the prompt. It is for analysis only, never a method to rank.
    """
    return bool(getattr(selector, "uses_label", False))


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
