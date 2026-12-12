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
import functools
import hashlib
import inspect
import json
import sys

from . import scorer
from .base import FrameSelector, check_selection, uses_label, uses_model
from .uniform import UniformEndsSelector, UniformSelector

from .appearance import HistCoverageSelector, SharpnessUniformSelector
from .dinov2 import Dinov2CoverageSelector
from .dafs_cached import DafsCachedSelector
from .focus_adapter import FocusBlipAdapter, BlipTopKAdapter
from .bolt import BoltBlipAdapter
from .random_select import SEEDS as RANDOM_SEEDS, RandomSelector
from .motion import MotionSelector
from .oracle import OracleSelector
from .hist_diff import HistDiffSelector
from .bolt_clip import BoltClipSelector

SELECTORS = {
    "sharpness_uniform": SharpnessUniformSelector,
    "hist_coverage": HistCoverageSelector,
    "dinov2_coverage": Dinov2CoverageSelector,
    "dafs_cached": DafsCachedSelector,
    "focus_blip_hf": FocusBlipAdapter,
    "blip_topk_hf": BlipTopKAdapter,
    "bolt_blip_hf": BoltBlipAdapter,
    **{f"random_s{s}": functools.partial(RandomSelector, s) for s in RANDOM_SEEDS},
    "uniform": UniformSelector,
    "uniform_ends": UniformEndsSelector,
    "motion_max": functools.partial(MotionSelector, "max"),
    "motion_min": functools.partial(MotionSelector, "min"),
    "oracle": OracleSelector,  # upper bound, sees the true class: analysis only, never ranked
    "hist_diff": HistDiffSelector,
    "bolt_clip": BoltClipSelector,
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


def selector_key(selector: FrameSelector, query: list[str] | None = None,
                 model: dict | None = None) -> str:
    """Short hash that changes when the selector's code, its settings or the query change.

    For selectors that use the model, `model` (model name, quantisation, prompt version) and
    the code of scorer.py are part of the key too: their selections depend on the model.

    It keeps selections made by an older version of a method from being reused. Call it right
    after get_selector(). Covers the selector's file and the files in frame_selectors/ that it
    imports at the top; code imported from anywhere else is not covered.
    """
    files = _source_files(type(selector).__module__, {})
    if uses_model(selector):
        if model is None:
            raise ValueError(f"{selector.name} uses the model: pass `model` to selector_key")
        files[scorer.__name__] = scorer.__file__
    else:
        model = None
    source = {}
    for name, path in files.items():
        with open(path, encoding="utf-8") as f:
            source[name] = f.read()
    parameters = getattr(selector, "cache_parameters", None)
    settings = parameters() if parameters is not None else vars(selector)
    try:
        extra = [model] if model else []  # keeps the keys of other selectors unchanged
        blob = json.dumps([source, settings, query] + extra, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{selector.name}: supply JSON-compatible settings via "
                         "cache_parameters()") from exc
    return hashlib.sha256(blob.encode()).hexdigest()[:8]
