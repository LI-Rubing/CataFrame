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
from frame_selectors.bolt import BoltBlipAdapter, inverse_transform_indices
from frame_selectors.uniform import midpoint_indices
from run import get_args

assert set(SELECTORS) == {'uniform', 'uniform_ends', 'sharpness_uniform', 'hist_coverage',
                          'dinov2_coverage', 'dafs_cached', 'focus_blip_hf', 'blip_topk_hf',
                          'bolt_blip_hf', *(f'random_s{s}' for s in range(5)),
                          'motion_max', 'motion_min', 'oracle', 'hist_diff', 'bolt_clip'}
assert get_args(['--model_revision', 'test']).model_revision == 'test'
for folder in ('focus', 'dafs'):
    root = ROOT / 'third_party' / folder
    source = json.loads((root / 'SOURCE.json').read_text())
    for name, digest in source['files'].items():
        path = root / ('dafs/' + name if folder == 'dafs' else name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
for name in SELECTORS:
    selector = get_selector(name)
    model = {'model': 'test'} if getattr(selector, 'uses_model', False) else None
    assert len(selector_key(selector, ['a', 'b', 'c', 'd'], model)) == 8

rng = np.random.default_rng(42)
frames = [rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(50)]
for name in ('uniform', 'uniform_ends', 'sharpness_uniform', 'hist_coverage', 'dinov2_coverage',
             'hist_diff', *(f'random_s{s}' for s in range(5))):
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
for cls in (FocusBlipAdapter, BlipTopKAdapter, BoltBlipAdapter):
    selector = cls(Scores())
    for k in (2, 4, 6):
        a = check_selection(selector.select(frames, k, ['a', 'b', 'c', 'd']), 50, k)
        assert a == selector.select(frames, k, ['a', 'b', 'c', 'd'])
# random: seeds differ, clips differ, same clip and seed repeat
other = [rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(50)]
picks = {s: get_selector(f'random_s{s}').select(frames, 4) for s in range(5)}
assert len({tuple(p) for p in picks.values()}) == 5
assert get_selector('random_s0').select(other, 4) != picks[0]
assert get_selector('random_s0').select(frames, 4) == picks[0]
assert len({selector_key(get_selector(f'random_s{s}'), ['a']) for s in range(5)}) == 5
# BOLT inverse transform sampling
for k in (1, 2, 4, 6):
    assert inverse_transform_indices([0.3] * 50, k) == midpoint_indices(50, k)
peak = [0.0] * 50; peak[20] = 1.0
for k in (2, 4, 6):
    out = check_selection(inverse_transform_indices(peak, k), 50, k)
    assert 20 in out and max(out) - min(out) <= k, out   # all near the single relevant frame
ramp = list(range(50))
out = inverse_transform_indices(ramp, 4)
assert out == sorted(out) and np.mean(out) > 25        # pulled towards high scores
assert inverse_transform_indices(ramp, 4, alpha=0.0)[0] < out[0]   # alpha=0: less pull
two = [0.0] * 50; two[5] = two[44] = 1.0
assert inverse_transform_indices(two, 2) == [5, 44]   # one quantile per peak, no duplicate
assert inverse_transform_indices(ramp, 60) == list(range(50))
for bad in (np.nan, np.inf, -np.inf):
    try:
        inverse_transform_indices([0, .1, .2, .8, 1, bad], 2); raise AssertionError(bad)
    except ValueError:
        pass
assert inverse_transform_indices([0, .1, .2, .8, 1], 2) == [3, 4]
# hist_diff: the picture changes colour at frames 15 and 35, otherwise still
from frame_selectors.hist_diff import HistDiffSelector, histogram_changes
cuts = [np.full((40, 40, 3), (200, 40, 40) if i < 15 else (40, 200, 40) if i < 35 else (40, 40, 200),
                np.uint8) for i in range(50)]
assert set(np.flatnonzero(histogram_changes(cuts) > 0.5)) == {15, 35}
hd = HistDiffSelector()
assert hd.select(cuts, 2) == [15, 35]                          # both changes
assert 15 in hd.select(cuts, 4) and 35 in hd.select(cuts, 4)   # + midpoints fill the rest
still = [np.full((40, 40, 3), 90, np.uint8)] * 50
assert hd.select(still, 4) == check_selection(hd.select(still, 4), 50, 4)
# bolt_clip: the sampling rule on given relevance scores (the CLIP encoder needs the GPU host)
from frame_selectors.bolt_clip import BoltClipSelector
bc = BoltClipSelector()
bc.relevance = lambda frames, query: np.r_[np.zeros(30), np.ones(20)]
for k in (2, 4, 6):
    out = check_selection(bc.select(frames, k, ['a', 'b']), 50, k)
    assert min(out) >= 30, out                                  # only from the relevant part
try:
    bc.select(frames, 2); raise AssertionError('query required')
except ValueError:
    pass
# motion: a moving bright square on a still background, the rest of the clip static
from frame_selectors.motion import MotionSelector
from frame_selectors.oracle import OracleSelector
from frame_selectors.scorer import FakeScorer
base = np.full((120, 160, 3), 60, np.uint8)
base[20:100, 30:130] = rng.integers(40, 200, (80, 100, 3), dtype=np.uint8)   # texture
clip = []
for i in range(40):
    f = base.copy()
    if 10 <= i < 20:                       # an "instrument" moves in frames 10-19 only
        x = 40 + 6 * (i - 10)
        f[50:70, x:x + 20] = 255
    clip.append(f)
mx, mn = MotionSelector('max'), MotionSelector('min')
scores = mx.frame_scores(clip)
assert scores[10:20].mean() > 5 * max(scores[25:].mean(), 1e-6), scores
for k in (2, 4):
    a, b = mx.select(clip, k), mn.select(clip, k)
    check_selection(a, 40, k); check_selection(b, 40, k)
    assert a == mx.select(clip, k) and b == mn.select(clip, k)
# K=2: interval 0-19 holds still frames 0-8 and moving frames 10-19
assert 10 <= mx.select(clip, 2)[0] <= 20                     # max finds the motion
assert mn.select(clip, 2)[0] < 10                            # min avoids it
# oracle: needs the label, keeps the frames whose TRUE class is most probable
class Probs:
    def __init__(self): self.calls = self.images = 0
    def class_probs(self, sets):
        self.calls += len(sets)
        return [[0.1, 0.1, 0.1, 0.7] if int(fs[0][0, 0, 0]) == 7 else [0.7, 0.1, 0.1, 0.1]
                for fs in sets]
marked = [np.full((8, 8, 3), 7 if i in (11, 31, 41) else 0, np.uint8) for i in range(50)]
o = OracleSelector()
assert o.scored_indices(50) == list(range(1, 50, 2))
assert o.select(marked, 3, scorer=Probs(), label=3) == [11, 31, 41]
assert o.last_details['any_correct']
assert 41 not in o.select(marked, 3, scorer=Probs(), label=0)
again = Probs(); o.select(marked, 2, scorer=again, label=3)
assert again.calls == 0                                        # scores reused across K
assert len(o.scored_indices(972)) <= 32
try:
    o.select(marked, 3, scorer=FakeScorer()); raise AssertionError('label required')
except ValueError:
    pass
try:
    require_remote_cuda()
except RuntimeError:
    pass
else:
    raise AssertionError('Expected local model execution rejection')
assert 'torch' not in sys.modules
print('PASS: registered methods incl. bolt, bolt_clip, hist_diff, random seeds, motion and oracle; vendored hashes; CPU/DINO policy; FOCUS/BLIP synthetic scoring; revision CLI; local execution blocked; no torch imported')
