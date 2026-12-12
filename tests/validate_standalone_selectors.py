"""CPU policy/portability checks; synthetic scores, no torch/checkpoint imports."""
from pathlib import Path
import hashlib
import json
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from frame_selectors import SELECTORS, get_selector, selector_key, check_selection
from frame_selectors.focus_adapter import FocusBlipAdapter, BlipTopKAdapter, require_remote_cuda
from run import get_args

assert set(SELECTORS) == {'uniform', 'uniform_ends', 'sharpness_uniform', 'hist_coverage',
                          'dinov2_coverage', 'dafs_cached', 'focus_blip_hf', 'blip_topk_hf'}
assert get_args(['--model_revision', 'test']).model_revision == 'test'
for folder in ('focus', 'dafs'):
    root = ROOT / 'third_party' / folder
    source = json.loads((root / 'SOURCE.json').read_text())
    for name, digest in source['files'].items():
        path = root / ('dafs/' + name if folder == 'dafs' else name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
for name in SELECTORS:
    assert len(selector_key(get_selector(name), ['a', 'b', 'c', 'd'])) == 8

rng = np.random.default_rng(42)
frames = [rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(50)]
for name in ('uniform', 'uniform_ends', 'sharpness_uniform', 'hist_coverage', 'dinov2_coverage'):
    selector = get_selector(name)
    if name == 'dinov2_coverage':
        # Exercise only its coverage policy, not the encoder.
        vectors = rng.normal(size=(50, 16))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        selector._embeddings = lambda images: vectors
    for k in (2, 4, 6):
        before = [f.copy() for f in frames]
        a = check_selection(selector.select(frames, k), 50, k)
        assert a == selector.select(frames, k), (name, k)
        assert all(np.array_equal(x, y) for x, y in zip(before, frames))

# Upstream uses VideoReader as an annotation only. Avoid a video backend in policy checks.
decord = types.ModuleType('decord')
decord.VideoReader = object
sys.modules.setdefault('decord', decord)
class Scores:
    def __init__(self):
        self.forward_batches = self.pair_evaluations = 0
    def score(self, images, query):
        self.forward_batches += 1
        self.pair_evaluations += len(images) * len(query)
        return [float(f[0, 0, 0]) / 255 for f in images]
for cls in (FocusBlipAdapter, BlipTopKAdapter):
    selector = cls(Scores())
    for k in (2, 4, 6):
        a = check_selection(selector.select(frames, k, ['a', 'b', 'c', 'd']), 50, k)
        assert a == selector.select(frames, k, ['a', 'b', 'c', 'd'])
try:
    require_remote_cuda()
except RuntimeError:
    pass
else:
    raise AssertionError('Expected local model execution rejection')
assert 'torch' not in sys.modules
print('PASS: eight registered methods; vendored hashes; CPU/DINO policy; FOCUS/BLIP synthetic scoring; revision CLI; local execution blocked; no torch imported')
