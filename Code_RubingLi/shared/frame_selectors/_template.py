"""Copy this file to add a selector."""
import numpy as np


class MySelector:
    # Must equal the key used in SELECTORS. Put hyperparameters in the name
    # (e.g. "motion_max_w5"): result files are named after it.
    name = "my_method"

    def select(self, frames: list[np.ndarray], k: int,
               query: list[str] | None = None) -> list[int]:
        raise NotImplementedError
