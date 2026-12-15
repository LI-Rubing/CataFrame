"""Lets a selector ask the VLM for class probabilities."""
import numpy as np


class ClassScorer:
    """Asks the loaded VLM (run.py creates it)."""

    def __init__(self, vlm, label_set: str, option_ids: list[int], batch_size: int = 8):
        self.vlm, self.label_set, self.option_ids = vlm, label_set, option_ids
        self.batch_size = batch_size
        self.n_classes = len(option_ids)
        self.reset()

    def reset(self):
        self.calls, self.images, self.seconds = 0, 0, 0.0

    def class_probs(self, frame_sets: list[list[np.ndarray]]) -> list[list[float]]:
        from PIL import Image

        from prompts import build_prompt
        _check(frame_sets)
        batch = [([Image.fromarray(f) for f in fs], build_prompt(len(fs), self.label_set))
                 for fs in frame_sets]
        probs, sec = self.vlm.option_probs(batch, self.option_ids, self.batch_size)
        self.calls += len(frame_sets)
        self.images += sum(len(fs) for fs in frame_sets)
        self.seconds += sec
        return probs


class FakeScorer:
    """Fake probabilities from the mean colour, for CPU tests."""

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
