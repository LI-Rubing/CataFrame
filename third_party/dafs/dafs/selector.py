"""Public DAFS interface."""

from pathlib import Path

from .registry import get_model_spec
from .result import SelectionResult
from .video import normalize_options


class DAFS:
    """Training-free, budget-aware frame selection for multiple-choice video QA.

    model identifies one of the validated checkpoints; model_path optionally
    points to an equivalent local copy. A selector is loaded once and reused.
    """

    def __init__(self, model="Qwen/Qwen3-VL-2B-Instruct", device="cuda", *,
                 model_path=None, cache_dir=None):
        self.model_id = model
        self.spec = get_model_spec(model)
        path = model_path or model
        if self.spec.family == "internvl":
            from .models.internvl import InternVLSelector
            self.backend = InternVLSelector(self.spec, path, device, cache_dir)
        else:
            from .models.qwen import QwenSelector
            self.backend = QwenSelector(self.spec, path, device, cache_dir)

    def rank(self, video_path, question, options, num_frames=32) -> SelectionResult:
        """Return frame indices, ranking scores, candidate metadata and layer index."""
        if not isinstance(num_frames, int) or num_frames < 1:
            raise ValueError("num_frames must be a positive integer")
        if not Path(video_path).is_file():
            raise FileNotFoundError(video_path)
        if not str(question).strip():
            raise ValueError("question must be nonempty")
        return self.backend.select(
            video_path, str(question), normalize_options(options), num_frames,
        )

    def select(self, video_path, question, options, num_frames=32) -> list[int]:
        """Return chronological, zero-based indices into the original video."""
        return self.rank(video_path, question, options, num_frames).frame_indices
