"""CPU-only, label-free candidates for the fixed-frame-budget study.

sharpness_uniform isolates image clarity while keeping temporal coverage.
hist_coverage chooses representative appearances under the same temporal constraint.
Neither method sees the true class or uses a learned model.
"""
import cv2
import numpy as np

from .uniform import midpoint_indices


def _features(frames):
    descriptors, clarity = [], []
    for frame in frames:
        # Fixed resolution makes the clarity score comparable within a clip.
        rgb = cv2.resize(frame, (96, 96), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # Ignore the outer image border (black corners / overlaid text).
        center = gray[10:-10, 10:-10]
        clarity.append(np.log1p(cv2.Laplacian(center, cv2.CV_32F).var()))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        cells = []
        for y in (0, 48):
            for x in (0, 48):
                hist = cv2.calcHist([hsv[y:y+48, x:x+48]], [0, 1, 2], None,
                                    [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
                cells.append(np.sqrt(hist / max(float(hist.sum()), 1.0)))
        descriptor = np.concatenate(cells)
        descriptors.append(descriptor / max(float(np.linalg.norm(descriptor)), 1e-12))
    clarity = np.asarray(clarity, dtype=np.float64)
    span = float(np.ptp(clarity))
    clarity = (clarity - clarity.min()) / span if span > 1e-8 else np.zeros_like(clarity)
    return np.asarray(descriptors), clarity


def _setup(frames, k):
    if k < 0:
        raise ValueError('k must be nonnegative')
    n = len(frames)
    k = min(k, n)
    if not k:
        return [], []
    # Same equal-width temporal intervals as uniform; the midpoint is the tie breaker.
    edges = [i * n // k for i in range(k + 1)]
    bins = [list(range(edges[i], edges[i+1])) for i in range(k)]
    return midpoint_indices(n, k), bins


class SharpnessUniformSelector:
    """One clear frame per temporal interval; uniform midpoints break ties."""
    name = 'sharpness_uniform'

    def select(self, frames, k, query=None):
        selected, bins = _setup(frames, k)
        if not selected or k >= len(frames):
            return selected
        _, clarity = _features(frames)
        return [max(group, key=lambda j: (clarity[j], -abs(j-mid), -j))
                for mid, group in zip(selected, bins)]


class HistCoverageSelector:
    """Cover recurring visual appearances, with one frame per temporal interval.

    Objective: mean_i max_{j selected} similarity(i,j) + weight * mean clarity(j).
    Coordinate ascent starts at uniform and only accepts a strict improvement, so a
    static clip stays uniform. Histogram features are a cheap appearance proxy,
    not semantic representations or a claim of improved recognition accuracy.
    """
    name = 'hist_coverage'

    def __init__(self):
        self.temperature = 0.15
        self.clarity_weight = 0.03
        self.passes = 3

    def select(self, frames, k, query=None):
        selected, bins = _setup(frames, k)
        if not selected or k >= len(frames):
            return selected
        descriptors, clarity = _features(frames)
        distance = np.clip(1.0 - descriptors @ descriptors.T, 0, 2)
        similarity = np.exp(-distance / self.temperature)

        def score(indices):
            return (float(similarity[:, indices].max(axis=1).mean())
                    + self.clarity_weight * float(clarity[indices].mean()))

        best = score(selected)
        for _ in range(self.passes):
            improved = False
            for slot, group in enumerate(bins):
                choice, value = selected[slot], best
                for j in group:
                    candidate = selected.copy()
                    candidate[slot] = j
                    trial = score(candidate)
                    if trial > value + 1e-7:
                        choice, value = j, trial
                if choice != selected[slot]:
                    selected[slot], best = choice, value
                    improved = True
            if not improved:
                break
        return selected
