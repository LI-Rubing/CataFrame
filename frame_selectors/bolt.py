"""BOLT inverse transform sampling (Liu et al., CVPR 2025), on the same BLIP scores as
blip_topk_hf and focus_blip_hf.

blip_topk_hf takes the k most relevant frames. BOLT turns the relevance scores into a
probability distribution and takes k evenly spaced quantiles of it, so frames come from
relevant regions but stay spread out. Because both use the same scores, comparing them
shows whether "relevant and spread out" beats "most relevant".

Following the paper (Eq. 5-7) and the official code (select_frames.py,
inverse_transform_sampling):
  s'_i = ((s_i - min s) / (max s - min s)) ** alpha,  F = cumsum(s') / sum(s'),
  frame for quantile u = first i with F(i) >= u.

Adaptations, all fixed before any run (not tuned):
  scores     HF BLIP ITM, mean over the class descriptions (as blip_topk_hf), instead of
             CLIP ViT-L/14, so that only the sampling rule differs between the two methods.
  alpha      2.5, the paper's value for EgoSchema, LongVideoBench and NextQA.
  quantiles  (i + 0.5) / k. The paper uses i / k (the last one is always the final frame
             with a nonzero score) and the code linspace(1/k, 1 - 1/k, k), which gives the
             same quantile twice for k = 2. With (i + 0.5) / k, equal scores give the
             uniform midpoints.
  duplicates the official code keeps them (the model sees one frame twice). Our interface
             needs k distinct frames, so a repeated frame is replaced by the nearest free
             frame (higher score first, then the earlier frame).
  flat       if all scores are equal, the uniform midpoints are returned.
  NaN / inf  raise an error: BLIP scores are probabilities, so such a value means the scorer
             failed, and silently selecting other frames would hide it.
"""
import numpy as np

from .focus_adapter import BLIP_REVISION, FocusBlipAdapter
from .uniform import midpoint_indices

ALPHA = 2.5


def inverse_transform_indices(scores, k: int, alpha: float = ALPHA) -> list[int]:
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if not np.all(np.isfinite(s)):
        raise ValueError(f"BOLT got non-finite relevance scores: {s[~np.isfinite(s)][:5]}")
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []
    span = float(s.max() - s.min())
    if span <= 1e-12:
        return midpoint_indices(n, k)
    w = ((s - s.min()) / span) ** alpha
    cdf = np.cumsum(w / w.sum())
    quantiles = (np.arange(k) + 0.5) / k
    picks = np.minimum(np.searchsorted(cdf, quantiles, side="left"), n - 1).tolist()
    chosen: list[int] = []
    for i in picks:
        if i in chosen:
            free = [j for j in range(n) if j not in chosen]
            i = min(free, key=lambda j: (abs(j - i), -s[j], j))
        chosen.append(int(i))
    return sorted(chosen)


class BoltBlipAdapter(FocusBlipAdapter):
    name = "bolt_blip_hf"

    def __init__(self, scorer=None):
        super().__init__(scorer)
        self.alpha = ALPHA

    def cache_parameters(self):
        return dict(method="BOLT inverse transform sampling", alpha=self.alpha,
                    quantiles="(i+0.5)/k", duplicates="nearest_free_frame",
                    blip_revision=BLIP_REVISION, scorer="HF_BLIP_ITM_fp32",
                    query_policy="all_options_mean_each_truncated_to_35_tokens")

    def select(self, frames, k, query=None):
        if not query:
            raise ValueError("All class descriptions required")
        self.last_details = None
        if len(frames) <= k:
            return list(range(len(frames)))
        before_batches, before_pairs = self.scorer.forward_batches, self.scorer.pair_evaluations
        scores = self.scorer.score(frames, query)
        selected = inverse_transform_indices(scores, k, self.alpha)
        self.last_details = dict(scores=scores, scored_indices=list(range(len(frames))),
                                 unique_scored_frames=len(frames),
                                 forward_batches=self.scorer.forward_batches - before_batches,
                                 frame_text_pairs=self.scorer.pair_evaluations - before_pairs,
                                 adaptation=self.cache_parameters())
        return selected
