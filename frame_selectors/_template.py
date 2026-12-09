"""Template for a new frame selector. Copy this file, rename the class, implement select().

Rules (see base.py):
  - input: all candidate frames of ONE clip (RGB uint8 arrays, temporal order) and k
  - output: k distinct indices, sorted ascending (all indices if fewer than k frames)
  - use only the pixels; no labels / phase names / clip position
  - must be deterministic (seed any randomness with a fixed seed, e.g. 42)
"""
import numpy as np


class MySelector:
    name = "my_method"  # must equal the key used in SELECTORS

    def select(self, frames: list[np.ndarray], k: int) -> list[int]:
        raise NotImplementedError
