"""Scheme B budget methods: uniform, motion/color/oracle densities, clip selectors."""
import numpy as np

from .appearance import _features
from .uniform import midpoint_indices

ALPHAS = (0.25, 0.5, 0.75)
SMOOTH_SEC = 5       # moving average of the change score, seconds
ORACLE_SIGMA = 5.0   # width of the bump around each true boundary, seconds
CLIP_SELECTORS = ("sharpness_uniform", "hist_coverage", "dinov2_coverage", "focus_blip_hf",
                  "blip_topk_hf")


def _isotonic(y: np.ndarray) -> np.ndarray:
    """Least-squares non-decreasing fit (pool adjacent violators)."""
    blocks = []  # [mean, size]
    for v in y.astype(float):
        blocks.append([v, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (m2, n2), (m1, n1) = blocks.pop(), blocks.pop()
            blocks.append([(m1 * n1 + m2 * n2) / (n1 + n2), n1 + n2])
    return np.concatenate([np.full(n, m) for m, n in blocks])


def place_by_density(p: np.ndarray, n: int) -> list[int]:
    """n sorted distinct indices at the quantiles of p, at least 1 s apart."""
    T = len(p)
    if n >= T:
        return list(range(T))
    # cumulative density in units of seconds: second t covers [cdf[t-1], cdf[t]); with a flat
    # density this is exactly 1, 2, ..., T, so a = 0 reproduces `uniform`
    cdf = np.cumsum(p * (T / p.sum()))
    x = np.searchsorted(cdf, (np.arange(n) + 0.5) * (T / n), side="right").clip(0, T - 1)
    # y_i >= y_{i-1} + 1  <=>  z = y - i non-decreasing; fit z, keep it inside [0, T - n]
    z = np.clip(_isotonic(x - np.arange(n)), 0, T - n)
    return (np.round(z).astype(int) + np.arange(n)).tolist()


def _per_second(d: np.ndarray) -> np.ndarray:
    """Per-second change score from frame differences, smoothed, sums to 1."""
    T = len(d)
    if T < 2:
        return np.full(T, 1.0 / max(T, 1))
    d = d.copy()
    d[0] = d[1]
    c = np.maximum(d, np.append(d[1:], d[-1]))
    w = min(SMOOTH_SEC, T)
    c = np.convolve(np.pad(c, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, "valid")
    c = np.maximum(c, 0)
    return c / c.sum() if c.sum() > 0 else np.full(T, 1.0 / T)


def motion_score(frames) -> np.ndarray:
    import cv2
    grey = []
    for f in frames:
        g = cv2.cvtColor(cv2.resize(f, (64, 48), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_RGB2GRAY).astype(np.float32)
        grey.append(g[5:-5, 6:-6])  # ignore the border (black corners, overlays)
    d = np.zeros(len(grey))
    for t in range(1, len(grey)):
        d[t] = np.abs(grey[t] - grey[t - 1]).mean()
    return _per_second(d)


def color_score(frames) -> np.ndarray:
    desc, _ = _features(frames)  # 2x2 cells of HSV histograms, unit length
    d = np.zeros(len(frames))
    d[1:] = np.clip(1 - np.sum(desc[1:] * desc[:-1], axis=1), 0, 2)
    return _per_second(d)


def oracle_score(boundaries, T: int) -> np.ndarray:
    """boundaries: indices t where the true phase of second t differs from second t-1."""
    if not len(boundaries):
        return np.full(T, 1.0 / T)
    t = np.arange(T)[:, None] + 0.5
    b = np.asarray(boundaries, dtype=float)[None, :]
    c = np.exp(-0.5 * ((t - b) / ORACLE_SIGMA) ** 2).sum(axis=1)
    return c / c.sum()


class DensityMethod:
    def __init__(self, kind: str, alpha: float):
        self.kind, self.alpha = kind, alpha
        self.name = f"{kind}_a{alpha:g}"
        self.uses_labels = kind == "oracle"

    def allocate(self, frames, n, context):
        T = len(frames)
        if self.kind == "motion":
            c = motion_score(frames)
        elif self.kind == "color":
            c = color_score(frames)
        else:
            c = oracle_score(context["boundaries"], T)
        return place_by_density((1 - self.alpha) / T + self.alpha * c, n)


class UniformMethod:
    name, uses_labels = "uniform", False

    def allocate(self, frames, n, context):
        return midpoint_indices(len(frames), n)


class ClipSelectorMethod:
    """A clip selector applied to all candidates of the video, k = n."""

    uses_labels = False

    def __init__(self, name: str, cache_dir: str | None = None):
        from . import get_selector
        self.name = name
        self.selector = get_selector(name, cache_dir)
        if hasattr(self.selector, "fps"):
            self.selector.fps = 1.0  # FOCUS: candidates are 1 per second here

    def allocate(self, frames, n, context):
        return self.selector.select(frames, n, query=context["query"])


def budget_methods(names=None, cache_dir: str | None = None) -> dict:
    """{name: method}; names may use the family names motion/color/oracle (all ALPHAS)."""
    names = names or ["uniform", "motion", "color", "oracle", *CLIP_SELECTORS]
    out = {}
    for name in names:
        if name == "uniform":
            out[name] = UniformMethod()
        elif name in ("motion", "color", "oracle"):
            for a in ALPHAS:
                m = DensityMethod(name, a)
                out[m.name] = m
        elif name.split("_a")[0] in ("motion", "color", "oracle") and "_a" in name:
            kind, a = name.split("_a")
            out[name] = DensityMethod(kind, float(a))
        elif name in CLIP_SELECTORS:
            out[name] = ClipSelectorMethod(name, cache_dir)
        else:
            raise KeyError(f"unknown budget method {name!r}")
    return out


def n_frames_for(budget_per_min: float, n_seconds: int) -> int:
    """Frames a video of n_seconds gets at budget_per_min frames per minute (at least 1)."""
    return max(1, min(n_seconds, int(round(budget_per_min * n_seconds / 60))))
