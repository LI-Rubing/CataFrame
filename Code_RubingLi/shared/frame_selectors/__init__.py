"""Selector registry."""
import hashlib
import inspect
import json
import os
import sys

from . import scorer
from .base import FrameSelector, check_selection, uses_model
from .uniform import UniformEndsSelector, UniformSelector

from .appearance import HistCoverageSelector, SharpnessUniformSelector
from .dinov2 import Dinov2CoverageSelector
from .dafs_cached import DafsCachedSelector
from .focus_adapter import FocusBlipAdapter, BlipTopKAdapter

SELECTORS = {
    "sharpness_uniform": SharpnessUniformSelector,
    "hist_coverage": HistCoverageSelector,
    "dinov2_coverage": Dinov2CoverageSelector,
    "dafs_cached": DafsCachedSelector,
    "focus_blip_hf": FocusBlipAdapter,
    "blip_topk_hf": BlipTopKAdapter,
    "uniform": UniformSelector,
    "uniform_ends": UniformEndsSelector,
}


def get_selector(name: str, cache_dir: str | None = None) -> FrameSelector:
    if name not in SELECTORS:
        raise KeyError(f"unknown selector {name!r}; available: {sorted(SELECTORS)}")
    selector = SELECTORS[name]()
    if selector.name != name:
        raise ValueError(f"SELECTORS[{name!r}] has name {selector.name!r}; they must be equal")
    if cache_dir is not None and hasattr(selector, "cache_dir"):
        selector.cache_dir = os.path.join(cache_dir, "embeddings", name)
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
    """Hash of selector code, settings and query, so old selections are not reused."""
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
