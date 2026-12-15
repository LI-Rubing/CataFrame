"""FOCUS with a HF BLIP scorer (not the original LAVIS one)."""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

from .devices import selector_device

CORE = Path(__file__).resolve().parents[1] / 'third_party/focus/focus.py'
CORE_SHA = '404e266328f051c0377688eac72fe5f24b777f52c008bf1103337b261c34beeb'
BLIP_REVISION = '19502f1e215844f7e48bd48473f86932486d3441'


class BlipScorer:
    """BLIP ITM score against the class descriptions, cached per frame."""

    def __init__(self, batch_size: int = 32):
        self.processor = self.model = None
        self.batch_size = batch_size
        self.forward_batches = self.pair_evaluations = 0
        self._cache = {}

    def _load(self):
        from transformers import BlipProcessor, BlipForImageTextRetrieval
        name = 'Salesforce/blip-itm-large-coco'
        self.device = selector_device()  # fp32 on every device, as in the benchmark
        self.processor = BlipProcessor.from_pretrained(name, revision=BLIP_REVISION)
        self.model = BlipForImageTextRetrieval.from_pretrained(
            name, revision=BLIP_REVISION).to(self.device).eval()

    def score(self, frames, query):
        import torch
        from PIL import Image
        if self.model is None:
            self._load()
        qkey = hashlib.sha1('\x00'.join(query).encode()).hexdigest()
        keys = [hashlib.sha1(np.ascontiguousarray(f).tobytes()).hexdigest() + qkey
                for f in frames]
        unique = list(dict.fromkeys(keys))
        first = {k: keys.index(k) for k in unique}
        todo = [k for k in unique if k not in self._cache]
        if todo:
            # one description per class: joining all and cutting at 35 tokens would favour the first
            texts = [self.processor(text=t, padding='max_length', truncation=True,
                                    max_length=35, return_tensors='pt') for t in query]
            with torch.inference_mode():
                for start in range(0, len(todo), self.batch_size):
                    part = todo[start:start + self.batch_size]
                    images = [Image.fromarray(frames[first[k]]) for k in part]
                    pixels = self.processor(images=images, return_tensors='pt')['pixel_values']
                    embeds = self.model.vision_model(
                        pixel_values=pixels.to(self.device)).last_hidden_state
                    atts = torch.ones(embeds.shape[:-1], dtype=torch.long, device=self.device)
                    per_option = []
                    for t in texts:
                        ids = t['input_ids'].to(self.device).expand(len(part), -1)
                        mask = t['attention_mask'].to(self.device).expand(len(part), -1)
                        hidden = self.model.text_encoder(
                            input_ids=ids, attention_mask=mask, encoder_hidden_states=embeds,
                            encoder_attention_mask=atts).last_hidden_state
                        itm = self.model.itm_head(hidden[:, 0, :])
                        per_option.append(itm.float().softmax(-1)[:, 1].cpu().numpy())
                    for k, value in zip(part, np.mean(per_option, axis=0)):
                        self._cache[k] = float(value)
                    self.forward_batches += 1
                    self.pair_evaluations += len(part) * len(query)
        return [self._cache[k] for k in keys]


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
