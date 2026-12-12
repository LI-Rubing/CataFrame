"""Oracle upper bound: how much better could ANY selection of K frames be? (analysis only)

It is the one selector that sees the true class (uses_label, see base.py), so it is never
ranked against the methods. It scores candidate frames one at a time with the experiment's own
model and prompt (scorer.class_probs([[frame]])), then keeps the K frames whose probability of
the TRUE class is highest; run.py then shows those K frames together, like any other method.

  oracle low, close to uniform  -> the bottleneck is the model, not the choice of frames
  oracle high, methods far below -> better selection could still help

At most `max_scored` evenly spaced candidates are scored (every other one of the 50 candidates
of a 10 s clip; about 32 of a long whole phase segment), which bounds the model calls per clip.
The scores are kept in memory for the process, so sweep.py scores each clip once for all K.

last_details (after select): scored_indices, true_probs, and any_correct: whether at least one
single frame alone is classified correctly (the share of such clips is the other half of the
bottleneck check in the experiment plan).
"""
import hashlib
import math

import numpy as np

_SCORES = {}  # frames digest -> class probabilities of the scored frames (this process only)
_MAX_MEMO = 20000


def _digest(frames, idx) -> str:
    h = hashlib.sha256(str((len(frames), idx)).encode())
    for i in idx:
        h.update(np.ascontiguousarray(frames[i][::8, ::8]).tobytes())
    return h.hexdigest()


class OracleSelector:
    name = "oracle"
    uses_model = True
    uses_label = True

    def __init__(self):
        self.max_scored = 32
        self.last_details = None

    def cache_parameters(self):
        # "details": selections cached since run.py stores last_details (any_correct); older
        # cached selections lack it, so they get another key and are not reused
        return {"max_scored": self.max_scored, "details": 1}

    def scored_indices(self, n: int) -> list[int]:
        step = max(1, math.ceil(n / self.max_scored))
        return list(range(step // 2, n, step))

    def select(self, frames, k, query=None, scorer=None, label=None):
        if label is None:
            raise ValueError("oracle needs the true class (label); run.py passes it")
        if scorer is None:
            raise ValueError("oracle needs the scorer (uses_model)")
        n = len(frames)
        if k >= n:
            return list(range(n))
        idx = self.scored_indices(n)
        if len(idx) < k:
            idx = list(range(n))
        key = (_digest(frames, idx), getattr(scorer, "question", None))  # scores depend on it
        if key not in _SCORES:
            if len(_SCORES) >= _MAX_MEMO:
                _SCORES.clear()
            _SCORES[key] = scorer.class_probs([[frames[i]] for i in idx])
        probs = np.asarray(_SCORES[key], dtype=float)
        true = probs[:, label]
        # highest true-class probability first; earlier frame wins a tie
        best = sorted(range(len(idx)), key=lambda j: (-true[j], idx[j]))[:k]
        self.last_details = {"scored_indices": idx, "true_probs": true.round(4).tolist(),
                             "any_correct": bool((probs.argmax(axis=1) == label).any())}
        return sorted(idx[j] for j in best)
