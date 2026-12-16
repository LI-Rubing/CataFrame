"""Instrument motion: residual motion after removing the global eye/microscope motion.

motion_max  in each of K equal temporal intervals, the frame with the MOST residual motion
            (frames where an instrument acts)
motion_min  the same with the LEAST residual motion (stable, sharp frames; Wolf, 1996, picks
            local minima of motion)
Comparing them answers whether moving or stable frames help the model more (H2 in the plan).

For every pair of neighbouring candidates:
  1. global motion: SIFT matches (Lowe, 2004) + RANSAC homography (Fischler & Bolles, 1981);
     identity if too few matches
  2. dense optical flow (Farneback, 2003) minus the flow the homography predicts = residual
  3. pair score = 95th percentile of the residual magnitude in the central 80% of the image
     (instruments are small, so a high percentile beats the mean)
A frame's score is the mean of the scores of the (one or two) pairs it belongs to.
Computed in grey at `size` px (longest side), which keeps it cheap; the frames are not changed.
Same equal temporal intervals as sharpness_uniform; distance to the midpoint breaks ties.
CPU only, no labels, no learned model.
"""
import cv2
import numpy as np

from .appearance import _setup


class MotionSelector:
    def __init__(self, mode: str):
        if mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', not {mode!r}")
        self.mode = mode
        self.name = f"motion_{mode}"
        self.size = 192
        self.ratio = 0.75       # Lowe's ratio test
        self.min_matches = 8
        self.percentile = 95
        self.border = 0.1       # share of each side left out of the score

    def cache_parameters(self):
        return {"mode": self.mode, "size": self.size, "ratio": self.ratio,
                "min_matches": self.min_matches, "percentile": self.percentile,
                "border": self.border}

    def _grey(self, frame):
        h, w = frame.shape[:2]
        s = min(1.0, self.size / max(h, w))
        small = cv2.resize(frame, (max(1, round(w * s)), max(1, round(h * s))),
                           interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    def _homography(self, sift, matcher, a, b):
        """Homography a -> b from SIFT matches, or None."""
        (ka, da), (kb, db) = a, b
        if da is None or db is None or len(ka) < self.min_matches or len(kb) < self.min_matches:
            return None
        good = [m for m, *rest in matcher.knnMatch(da, db, k=2)
                if rest and m.distance < self.ratio * rest[0].distance]
        if len(good) < self.min_matches:
            return None
        src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        return H

    def frame_scores(self, frames) -> np.ndarray:
        grey = [self._grey(f) for f in frames]
        n = len(grey)
        if n < 2:
            return np.zeros(n)
        h, w = grey[0].shape
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        points = np.stack([xs, ys, np.ones_like(xs)], axis=-1)  # h x w x 3
        by, bx = int(h * self.border), int(w * self.border)
        sift = cv2.SIFT_create(nfeatures=500)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        feats = [sift.detectAndCompute(g, None) for g in grey]
        pair = np.zeros(n - 1)
        for i in range(n - 1):
            flow = cv2.calcOpticalFlowFarneback(grey[i], grey[i + 1], None,
                                                0.5, 3, 15, 3, 5, 1.2, 0)
            H = self._homography(sift, matcher, feats[i], feats[i + 1])
            if H is not None:
                moved = points @ H.T.astype(np.float32)
                with np.errstate(divide="ignore", invalid="ignore"):
                    glob = moved[..., :2] / moved[..., 2:3] - points[..., :2]
                if np.isfinite(glob).all():
                    flow = flow - glob
            mag = np.linalg.norm(flow[by:h - by, bx:w - bx], axis=-1)
            pair[i] = float(np.percentile(mag, self.percentile))
        scores = np.empty(n)
        scores[0], scores[-1] = pair[0], pair[-1]
        scores[1:-1] = (pair[:-1] + pair[1:]) / 2
        return scores

    def select(self, frames, k, query=None):
        selected, bins = _setup(frames, k)
        if not selected or k >= len(frames):
            return selected
        m = self.frame_scores(frames)
        sign = 1.0 if self.mode == "max" else -1.0
        return [max(group, key=lambda j: (sign * m[j], -abs(j - mid), -j))
                for mid, group in zip(selected, bins)]
