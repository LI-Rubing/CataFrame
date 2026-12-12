"""Template for a new frame selector. Copy this file, rename the class, implement select().

Rules (see base.py):
  - input: all candidate frames of ONE clip (RGB uint8 arrays, temporal order), k, and query
    (the prompt's class descriptions; ignore it unless the method is query-aware)
  - output: k distinct indices, sorted ascending (all indices if fewer than k frames)
  - use only the pixels and the query; no labels / correct phase / clip position
  - do not modify `frames` (copy a frame before drawing on it)
  - must be deterministic (seed any randomness with a fixed seed, e.g. 42)
  - load heavy models on the first call of select(), not in __init__
  - to ask the VLM itself (e.g. HypoKFS): set `uses_model = True` and add a `scorer` argument,
    select(frames, k, query=None, scorer=None); scorer.class_probs([[f1], [f2, f3]]) gives the
    class probabilities for those frames (see scorer.py). Needs a label set with at most 9
    classes (rel4).
Test it without a GPU: python check_selectors.py --selectors my_method
"""
import numpy as np


class MySelector:
    # Must equal the key used in SELECTORS. Put hyperparameters in the name
    # (e.g. "motion_max_w5"): result files are named after it.
    name = "my_method"

    def select(self, frames: list[np.ndarray], k: int,
               query: list[str] | None = None) -> list[int]:
        raise NotImplementedError
