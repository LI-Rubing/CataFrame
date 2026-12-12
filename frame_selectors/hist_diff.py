"""Colour-histogram change: the frames that differ most from the frame before them.

The idea of histogram-based shot boundary detection (Zhang et al., 1993): a large change of the
colour histogram marks a change of scene. Here it tests whether frames where the picture
changes (an instrument enters or leaves, a new phase starts) are more informative.

Fixed before any run, from the experiment plan (not tuned):
  feature    HSV histogram with 16 x 4 x 4 bins of the frame resized to 96 x 96, normalised
  change     Bhattacharyya distance to the previous candidate (cv2.compareHist); 0 for the
             first candidate, which has no previous frame
  selection  candidates in order of decreasing change, keeping only those at least
             n / (2K) candidates away from every frame already chosen (ties: earlier frame)
  fill       if fewer than K frames qualify, the uniform midpoints fill the rest (a midpoint
             already taken is replaced by the nearest free frame)
Never sees the true class or uses a learned model.
"""
import cv2
import numpy as np

from .uniform import midpoint_indices


def histogram_changes(frames) -> np.ndarray:
    hists = []
    for frame in frames:
        small = cv2.resize(frame, (96, 96), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256])
        hists.append(cv2.normalize(h, None).flatten().astype(np.float32))
    change = np.zeros(len(frames))
    for i in range(1, len(frames)):
        change[i] = cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA)
    return change


class HistDiffSelector:
    name = "hist_diff"

    def select(self, frames, k, query=None):
        if k < 0:
            raise ValueError("k must be nonnegative")
        n = len(frames)
        if k >= n:
            return list(range(n))
        if k == 0:
            return []
        change = histogram_changes(frames)
        gap = max(1, n // (2 * k))
        chosen: list[int] = []
        for i in sorted(range(n), key=lambda j: (-change[j], j)):
            if all(abs(i - j) >= gap for j in chosen):
                chosen.append(i)
                if len(chosen) == k:
                    break
        for mid in midpoint_indices(n, k):
            if len(chosen) == k:
                break
            free = [j for j in range(n) if j not in chosen]
            chosen.append(min(free, key=lambda j: (abs(j - mid), j)))
        return sorted(chosen)
