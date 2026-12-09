import numpy as np


class UniformSelector:
    """k evenly spaced indices over [0, n-1] (first and last frame included)."""

    name = "uniform"

    def select(self, frames, k):
        n = len(frames)
        if k >= n:
            return list(range(n))
        if k == 1:
            return [(n - 1) // 2]
        # spacing (n-1)/(k-1) >= 1 when k <= n, so rounded indices are already distinct
        idx = np.round(np.linspace(0, n - 1, k)).astype(int)
        return sorted(set(idx.tolist()))
