"""Selector outputs in original video frame coordinates."""

from dataclasses import dataclass, asdict


@dataclass
class SelectionResult:
    frame_indices: list[int]
    candidate_frame_indices: list[int]
    unit_frame_indices: list[list[int]]
    scores: list[float]
    option_scores: dict[str, list[float]]
    selected_unit_indices: list[int]
    fps: float
    duration: float
    tokens_per_frame: int
    layer_index: int

    def to_dict(self):
        return asdict(self)
