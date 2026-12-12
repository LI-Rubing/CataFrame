"""Efficient attention-based frame selection for long videos."""

from .registry import MODEL_REGISTRY, LAYER_MAP
from .result import SelectionResult
from .selector import DAFS

__all__ = ["DAFS", "SelectionResult", "MODEL_REGISTRY", "LAYER_MAP"]
