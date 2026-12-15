"""Validated selector checkpoints and their fixed attention layers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    family: str
    layer_index: int  # zero-based decoder layer
    retained_layers: int | None = None


MODEL_REGISTRY = {
    "Qwen/Qwen3.5-2B": ModelSpec("qwen35", 15),
    "Qwen/Qwen3-VL-2B-Instruct": ModelSpec("qwen3vl", 14),
    "Qwen/Qwen2.5-VL-3B-Instruct": ModelSpec("qwen25vl", 23),
    "OpenGVLab/InternVL3_5-2B": ModelSpec("internvl", 11, 12),
    "OpenGVLab/InternVL3_5-4B": ModelSpec("internvl", 13, 14),
    "OpenGVLab/InternVL3_5-8B": ModelSpec("internvl", 13, 14),
}

LAYER_MAP = {model: spec.layer_index for model, spec in MODEL_REGISTRY.items()}


def get_model_spec(model_id: str) -> ModelSpec:
    try:
        return MODEL_REGISTRY[model_id]
    except KeyError:
        raise ValueError(
            f"Unsupported selector {model_id!r}. Supported checkpoints: "
            + ", ".join(MODEL_REGISTRY)
        ) from None
