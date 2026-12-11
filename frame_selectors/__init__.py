"""Registry of frame selectors.

Named `frame_selectors` (not `selectors`) because a top-level `selectors` package
would shadow Python's standard-library `selectors` module and break `subprocess`,
torch and transformers.

To add a method:
  1. copy `_template.py` to e.g. `histogram.py` and implement `select()`
  2. register it below: SELECTORS["histogram"] = HistogramSelector
  3. test it (no GPU needed):  python check_selectors.py --selectors histogram
  4. run:  python run.py --selector histogram --k 4 ...
Nothing else in the pipeline has to change.
"""
import hashlib
import inspect
import json
import sys

from .base import FrameSelector, check_selection
from .uniform import UniformEndsSelector, UniformSelector

SELECTORS = {
    "uniform": UniformSelector,
    "uniform_ends": UniformEndsSelector,
    # "hist_diff": HistDiffSelector,       # TODO (team): frame_selectors/hist_diff.py
    # "motion_max": MotionMaxSelector,     # TODO (team): frame_selectors/motion.py
}


def get_selector(name: str) -> FrameSelector:
    if name not in SELECTORS:
        raise KeyError(f"unknown selector {name!r}; available: {sorted(SELECTORS)}")
    selector = SELECTORS[name]()
    if selector.name != name:
        raise ValueError(f"SELECTORS[{name!r}] has name {selector.name!r}; they must be equal")
    return selector


def _source_files(module_name: str, found: dict) -> dict:
    """{module name: file} of a module and the frame_selectors modules it imports from."""
    module = sys.modules[module_name]
    found[module_name] = module.__file__
    for obj in vars(module).values():
        name = obj.__name__ if inspect.ismodule(obj) else getattr(obj, "__module__", None)
        if isinstance(name, str) and name.startswith(__name__ + ".") and name not in found:
            _source_files(name, found)
    return found


def selector_key(selector: FrameSelector, query: list[str] | None = None) -> str:
    """Short hash that changes when the selector's code, its settings or the query change.

    It keeps selections made by an older version of a method from being reused. Call it right
    after get_selector(). Covers the selector's file and the files in frame_selectors/ that it
    imports at the top; code imported from anywhere else is not covered.
    """
    source = {}
    for name, path in _source_files(type(selector).__module__, {}).items():
        with open(path, encoding="utf-8") as f:
            source[name] = f.read()
    parameters = getattr(selector, "cache_parameters", None)
    settings = parameters() if parameters is not None else vars(selector)
    try:
        blob = json.dumps([source, settings, query], sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{selector.name}: supply JSON-compatible settings via "
                         "cache_parameters()") from exc
    return hashlib.sha256(blob.encode()).hexdigest()[:8]
