import numpy as np


def midpoint_indices(n: int, k: int) -> list[int]:
    """Split n frames into k equal segments and return the middle frame of each."""
    if k >= n:
        return list(range(n))
    # floor((i + 0.5) * n / k) in integer arithmetic; distinct because n / k > 1
    return [(2 * i + 1) * n // (2 * k) for i in range(k)]


class UniformSelector:
    """Main baseline: midpoints of k equal segments (as in TSN, Wang et al., 2016)."""

    name = "uniform"

    def select(self, frames, k, query=None):
        return midpoint_indices(len(frames), k)


class UniformEndsSelector:
    """k evenly spaced indices over [0, n-1], first and last frame included.

    This was called "uniform" in the first test run. With k = 2 it sees only the two ends of
    the clip, so the midpoint version above is the main baseline.
    """

    name = "uniform_ends"

    def select(self, frames, k, query=None):
        n = len(frames)
        if k >= n:
            return list(range(n))
        if k == 1:
            return [(n - 1) // 2]
        # spacing (n-1)/(k-1) >= 1 when k <= n, so rounded indices are already distinct
        idx = np.round(np.linspace(0, n - 1, k)).astype(int)
        return sorted(set(idx.tolist()))
