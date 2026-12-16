"""What a frame selector may ask the VLM: class probabilities for frames it chooses.

Selectors with `uses_model = True` (for example HypoKFS) receive a scorer in select():

    probs = scorer.class_probs([[frames[3]], [frames[10], frames[40]]])
    # probs[0]: probabilities of the n_classes answers for frame 3 alone
    # probs[1]: the same for frames 10 and 40 shown together

The prompt is the experiment's own prompt for that number of frames (prompts.build_prompt),
so the selector sees the same answer options as the final call. The scorer never knows the
correct class. Every call is counted: model time is part of a method's selection cost.
"""
import numpy as np


class ClassScorer:
    """Asks the loaded VLM (run.py creates it)."""

    def __init__(self, vlm, label_set: str, option_ids: list[int], batch_size: int = 8,
                 question: str = "single"):
        self.vlm, self.label_set, self.option_ids = vlm, label_set, option_ids
        self.question = question
        self.batch_size = batch_size
        self.n_classes = len(option_ids)
        self.reset()

    def reset(self):
        self.calls, self.images, self.seconds = 0, 0, 0.0

    def class_probs(self, frame_sets: list[list[np.ndarray]]) -> list[list[float]]:
        from PIL import Image

        from prompts import build_prompt
        _check(frame_sets)
        batch = [([Image.fromarray(f) for f in fs],
                  build_prompt(len(fs), self.label_set, self.question))
                 for fs in frame_sets]
        probs, sec = self.vlm.option_probs(batch, self.option_ids, self.batch_size)
        self.calls += len(frame_sets)
        self.images += sum(len(fs) for fs in frame_sets)
        self.seconds += sec
        return probs


class FakeScorer:
    """No model: made-up but deterministic probabilities from the mean colour of the frames.

    check_selectors.py uses it to test the rules (valid output, determinism, frames left
    unchanged) without a GPU. The numbers mean nothing.
    """

    def __init__(self, n_classes: int = 4):
        self.n_classes = n_classes
        self.reset()

    def reset(self):
        self.calls, self.images, self.seconds = 0, 0, 0.0

    def class_probs(self, frame_sets):
        _check(frame_sets)
        out = []
        for fs in frame_sets:
            m = np.mean([f.reshape(-1, 3).mean(0) for f in fs], axis=0) / 255  # mean RGB
            z = np.array([np.sin(7 * (c + 1) * m.sum() + c) for c in range(self.n_classes)])
            p = np.exp(3 * z)
            out.append((p / p.sum()).tolist())
        self.calls += len(frame_sets)
        self.images += sum(len(fs) for fs in frame_sets)
        return out


def _check(frame_sets):
    if not isinstance(frame_sets, (list, tuple)) or not frame_sets:
        raise ValueError("class_probs expects a non-empty list of frame lists")
    for fs in frame_sets:
        if not isinstance(fs, (list, tuple)) or not fs:
            raise ValueError("each item of class_probs(...) must be a non-empty list of frames")
