"""Registry of frame selectors.

Named `frame_selectors` (not `selectors`) because a top-level `selectors` package
would shadow Python's standard-library `selectors` module and break `subprocess`,
torch and transformers.

To add a method:
  1. copy `_template.py` to e.g. `histogram.py` and implement `select()`
  2. register it below: SELECTORS["histogram"] = HistogramSelector
  3. run:  python run.py --selector histogram --k 4 ...
Nothing else in the pipeline has to change.
"""
from .base import FrameSelector, check_selection
from .uniform import UniformSelector

SELECTORS = {
    "uniform": UniformSelector,
    # "histogram": HistogramSelector,      # TODO (team): frame_selectors/histogram.py
    # "sift_ransac": SiftRansacSelector,   # TODO (team): frame_selectors/sift_ransac.py
}


def get_selector(name: str) -> FrameSelector:
    if name not in SELECTORS:
        raise KeyError(f"unknown selector {name!r}; available: {sorted(SELECTORS)}")
    return SELECTORS[name]()
