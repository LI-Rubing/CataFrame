"""Pinned FOCUS core with an explicitly different HF BLIP scoring adapter.

This is a medical-task adaptation, not a numerically verified reproduction of
the authors' LAVIS scorer. No target label is available to this module.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

CORE = Path(__file__).resolve().parents[1] / 'third_party/focus/focus.py'
CORE_SHA = '404e266328f051c0377688eac72fe5f24b777f52c008bf1103337b261c34beeb'
BLIP_REVISION = '19502f1e215844f7e48bd48473f86932486d3441'


def require_remote_cuda():
    import os
    import platform
    if platform.system() != 'Linux' or os.environ.get('CATAFRAME_REMOTE_RUN') != 'HAPI':
        raise RuntimeError('Model execution requires the designated HAPI Linux GPU host')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU/MPS fallback')


class BlipScorer:
    def __init__(self):
        self.processor = self.model = None
        self.forward_batches = self.pair_evaluations = 0

    def score(self, frames, query):
        require_remote_cuda()
        import torch
        from PIL import Image
        from transformers import BlipProcessor, BlipForImageTextRetrieval
        if self.model is None:
            name = 'Salesforce/blip-itm-large-coco'
            self.processor = BlipProcessor.from_pretrained(name, revision=BLIP_REVISION)
            self.model = BlipForImageTextRetrieval.from_pretrained(
                name, revision=BLIP_REVISION).to('cuda').eval()
        # Give every class equal access; concatenating all options then truncating
        # to 35 tokens would silently favor the first class.
        per_option = []
        with torch.inference_mode():
            for text in query:
                values = []
                for start in range(0, len(frames), 8):
                    images = [Image.fromarray(f) for f in frames[start:start + 8]]
                    inputs = self.processor(images=images, text=[text] * len(images),
                                            padding='max_length', truncation=True,
                                            max_length=35, return_tensors='pt').to('cuda')
                    output = self.model(**inputs, use_itm_head=True)
                    values.extend(output.itm_score.float().softmax(-1)[:, 1].cpu().tolist())
                    self.forward_batches += 1
                    self.pair_evaluations += len(images)
                per_option.append(values)
        return np.mean(per_option, axis=0).tolist()


class FrameTimeline:
    def __init__(self, frames, fps):
        self.frames, self.fps = frames, fps

    def __len__(self):
        return len(self.frames)

    def get_avg_fps(self):
        return self.fps


def load_focus():
    if not CORE.is_file() or hashlib.sha256(CORE.read_bytes()).hexdigest() != CORE_SHA:
        raise RuntimeError('Missing or changed pinned FOCUS core')
    name = '_cataframe_pinned_focus'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, CORE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name].FOCUS


class FocusBlipAdapter:
    name = 'focus_blip_hf'

    def __init__(self, scorer=None):
        self.scorer = scorer or BlipScorer()
        self.fps = 5.0
        self.seed = 42
        self.last_details = None

    def cache_parameters(self):
        return dict(upstream_commit='d469757cd89976117467294fd1f177026d1a627d',
                    core_sha256=CORE_SHA, blip_revision=BLIP_REVISION,
                    fps=self.fps, seed=self.seed, scorer='HF_BLIP_ITM_fp32',
                    query_policy='all_options_mean_each_truncated_to_35_tokens',
                    min_gap_sec=0.0, focus_parameters='upstream_constructor_defaults')

    def select(self, frames, k, query=None):
        if not query:
            raise ValueError('All class descriptions required')
        self.last_details = None
        if len(frames) <= k:
            return list(range(len(frames)))
        scored = {}
        before_batches = self.scorer.forward_batches
        before_pairs = self.scorer.pair_evaluations

        def similarity(video, _text, indices):
            scores = self.scorer.score([frames[i] for i in indices], query)
            scored.update(zip(map(int, indices), map(float, scores)))
            return scores

        core = load_focus()(similarity_fn=similarity)
        selected, details = core.select_keyframes(
            FrameTimeline(frames, self.fps), '', k, min_gap_sec=0.0,
            rng=np.random.default_rng(self.seed))
        self.last_details = dict(
            upstream=details, scored_indices=sorted(scored),
            scores=[scored[i] for i in sorted(scored)],
            unique_scored_frames=len(scored),
            forward_batches=self.scorer.forward_batches - before_batches,
            frame_text_pairs=self.scorer.pair_evaluations - before_pairs,
            adaptation=self.cache_parameters())
        return selected


class BlipTopKAdapter(FocusBlipAdapter):
    name = 'blip_topk_hf'

    def select(self, frames, k, query=None):
        if not query:
            raise ValueError('All class descriptions required')
        before_batches, before_pairs = self.scorer.forward_batches, self.scorer.pair_evaluations
        scores = self.scorer.score(frames, query)
        selected = sorted(np.argsort(-np.asarray(scores), kind='stable')[:k].tolist())
        self.last_details = dict(scores=scores, scored_indices=list(range(len(frames))),
                                 unique_scored_frames=len(frames),
                                 forward_batches=self.scorer.forward_batches - before_batches,
                                 frame_text_pairs=self.scorer.pair_evaluations - before_pairs,
                                 adaptation=self.cache_parameters())
        return selected
