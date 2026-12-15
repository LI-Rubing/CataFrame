"""DINOv2 coverage selector."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .appearance import _features, _setup
from .devices import selector_device


@lru_cache(maxsize=1)
def _encoder(model_name, revision):
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = selector_device()
    # fp16 on any GPU (as in the benchmark), fp32 on CPU
    dtype = torch.float16 if device.startswith('cuda') else torch.float32
    processor = AutoImageProcessor.from_pretrained(model_name, revision=revision)
    model = AutoModel.from_pretrained(model_name, revision=revision).to(device=device, dtype=dtype).eval()
    return processor, model, device, dtype


class Dinov2CoverageSelector:
    """One frame per interval, by DINOv2 features."""
    name = 'dinov2_coverage'

    def __init__(self):
        self.model_name = 'facebook/dinov2-small'
        self.revision = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
        self.temperature = 0.15
        self.clarity_weight = 0.03
        self.passes = 3
        self.batch_size = 16
        # run.py and check_selectors.py set this to {--cache_dir}/embeddings/dinov2_coverage
        self.cache_dir = 'cache/embeddings/dinov2_coverage'

    def cache_parameters(self):
        return {key: value for key, value in vars(self).items() if key != 'cache_dir'}

    def _embeddings(self, frames):
        # the code is part of the cache key
        digest = hashlib.sha256(Path(__file__).read_bytes())
        digest.update(json.dumps([self.model_name, self.revision]).encode())
        for frame in frames:
            digest.update(str(frame.shape).encode())
            digest.update(np.ascontiguousarray(frame).tobytes())
        path = Path(self.cache_dir) / (digest.hexdigest() + '.npy')
        if path.exists():
            try:
                cached = np.load(path, allow_pickle=False)
                if cached.ndim == 2 and len(cached) == len(frames):
                    return cached
            except (OSError, ValueError, EOFError):
                pass  # unreadable file (e.g. left by an old crash): compute and replace it
        processor, model, device, dtype = _encoder(self.model_name, self.revision)
        import torch
        from PIL import Image

        vectors = []
        with torch.inference_mode():
            for start in range(0, len(frames), self.batch_size):
                images = [Image.fromarray(frame) for frame in frames[start:start+self.batch_size]]
                inputs = processor(images=images, return_tensors='pt').to(device=device, dtype=dtype)
                output = model(**inputs).last_hidden_state[:, 0].float()
                output = torch.nn.functional.normalize(output, dim=-1)
                vectors.append(output.cpu().numpy())
        embeddings = np.concatenate(vectors)
        path.parent.mkdir(parents=True, exist_ok=True)
        # write to a temporary file, then rename: a crash never leaves a cut file
        tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        with tmp.open('wb') as stream:
            np.save(stream, embeddings, allow_pickle=False)
        os.replace(tmp, path)
        return embeddings

    def select(self, frames, k, query=None):
        selected, bins = _setup(frames, k)
        if not selected or k >= len(frames):
            return selected
        embeddings = self._embeddings(frames)
        _, clarity = _features(frames)
        similarity = np.exp(-np.clip(1 - embeddings @ embeddings.T, 0, 2) / self.temperature)

        def score(indices):
            return (float(similarity[:, indices].max(axis=1).mean())
                    + self.clarity_weight * float(clarity[indices].mean()))

        best = score(selected)
        for _ in range(self.passes):
            improved = False
            for slot, group in enumerate(bins):
                choice, value = selected[slot], best
                for j in group:
                    candidate = selected.copy()
                    candidate[slot] = j
                    trial = score(candidate)
                    if trial > value + 1e-7:
                        choice, value = j, trial
                if choice != selected[slot]:
                    selected[slot], best = choice, value
                    improved = True
            if not improved:
                break
        return selected
