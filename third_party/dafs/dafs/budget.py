"""Fixed duration-dependent policy (flash_best_average)."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Budget:
    max_frames: int
    tokens_per_frame: int


# Exclusive upper duration bound in seconds, candidate frames, tokens/frame.
BUDGET_POLICY = (
    (30, 64, 144),
    (120, 128, 100),
    (1800, 384, 64),
    (3600, 1024, 49),
    (math.inf, 2048, 16),
)


def budget_for_duration(duration: float) -> Budget:
    if not math.isfinite(duration) or duration < 0:
        raise ValueError(f"Invalid duration: {duration}")
    for upper, frames, tokens in BUDGET_POLICY:
        if duration < upper:
            return Budget(frames, tokens)
    raise AssertionError("Unreachable")
