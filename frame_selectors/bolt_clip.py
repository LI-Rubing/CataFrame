"""BOLT as in the paper: CLIP ViT-L/14 relevance + inverse transform sampling (Liu et al., CVPR
2025). The query-aware method of experiment 1 (H3).

bolt_blip_hf uses BLIP scores so that it differs from blip_topk_hf only in the sampling rule;
this one uses the paper's own scorer, CLIP ViT-L/14 (Radford et al., 2021).

Fixed before any run (not tuned):
  relevance  cosine similarity between each candidate and each class description in the
             prompt (`query`, all classes, never the true one), maximum over the classes
  text       each description is truncated to CLIP's 77 tokens
  sampling   inverse_transform_indices from bolt.py: alpha 2.5, quantiles (i + 0.5) / K
GPU only (HAPI guard, as the other learned selectors). Image embeddings are cached on disk by
the exact pixels and the pinned revision, so K = 2, 4, 6 encode each clip once.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from .bolt import ALPHA, inverse_transform_indices

CLIP_NAME = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
DEVICE = "cuda"  # tests replace it to run a tiny model on the CPU


def _features(output):
    """Projected CLIP features: a tensor in older transformers, pooler_output in 5.x."""
    return getattr(output, "pooler_output", output).float()


@lru_cache(maxsize=1)
def _clip(name, revision):
    if DEVICE == "cuda":
        from .focus_adapter import require_remote_cuda
        require_remote_cuda()
    from transformers import CLIPModel, CLIPProcessor
    processor = CLIPProcessor.from_pretrained(name, revision=revision)
    model = CLIPModel.from_pretrained(name, revision=revision).to(DEVICE).eval()
    return processor, model


class BoltClipSelector:
    name = "bolt_clip"

    def __init__(self):
        self.model_name = CLIP_NAME
        self.revision = CLIP_REVISION
        self.alpha = ALPHA
        self.batch_size = 32
        self.cache_dir = "cache/embeddings/clip"

    def cache_parameters(self):
        return {key: value for key, value in vars(self).items() if key != "cache_dir"}

    def _image_embeddings(self, frames):
        import torch
        from PIL import Image

        digest = hashlib.sha256(json.dumps([self.model_name, self.revision]).encode())
        for frame in frames:
            digest.update(str(frame.shape).encode())
            digest.update(np.ascontiguousarray(frame).tobytes())
        path = Path(self.cache_dir) / (digest.hexdigest() + ".npy")
        if path.exists():
            return np.load(path, allow_pickle=False)
        processor, model = _clip(self.model_name, self.revision)
        vectors = []
        with torch.inference_mode():
            for start in range(0, len(frames), self.batch_size):
                images = [Image.fromarray(f) for f in frames[start:start + self.batch_size]]
                inputs = processor(images=images, return_tensors="pt").to(DEVICE)
                v = _features(model.get_image_features(**inputs))
                vectors.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        embeddings = np.concatenate(vectors)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{np.random.randint(1 << 30)}.tmp")
        with tmp.open("wb") as stream:
            np.save(stream, embeddings, allow_pickle=False)
        tmp.replace(path)
        return embeddings

    def _text_embeddings(self, query):
        import torch
        processor, model = _clip(self.model_name, self.revision)
        with torch.inference_mode():
            inputs = processor(text=list(query), padding=True, truncation=True, max_length=77,
                               return_tensors="pt").to(DEVICE)
            v = _features(model.get_text_features(**inputs))
            return torch.nn.functional.normalize(v, dim=-1).cpu().numpy()

    def relevance(self, frames, query) -> np.ndarray:
        """Per candidate: highest cosine similarity to any class description."""
        return (self._image_embeddings(frames) @ self._text_embeddings(query).T).max(axis=1)

    def select(self, frames, k, query=None):
        if not query:
            raise ValueError("bolt_clip needs the descriptions of all classes as query")
        if k >= len(frames):
            return list(range(len(frames)))
        return inverse_transform_indices(self.relevance(frames, query), k, self.alpha)
