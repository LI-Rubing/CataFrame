"""Random baseline: k frames drawn at random, without replacement.

Registered as random_s0 ... random_s4 (one result file per seed). Their spread shows how
much accuracy changes by chance alone: a method whose gain stays inside that band has not
shown an effect.

The draw depends on the seed and on the clip, so different clips get different frames, and
running the same clip again gives the same frames. The clip is identified by a hash of a few
subsampled pixels; the pixels are only used as a random seed, never to choose good frames.
"""
import hashlib

import numpy as np

SEEDS = range(5)


class RandomSelector:
    def __init__(self, seed: int = 0):
        self.seed = seed
        self.name = f"random_s{seed}"

    def select(self, frames, k, query=None):
        n = len(frames)
        if k >= n:
            return list(range(n))
        digest = hashlib.sha256(str(n).encode())
        for f in (frames[0], frames[n // 2], frames[-1]):
            digest.update(np.ascontiguousarray(f[::16, ::16]).tobytes())
        clip_seed = int.from_bytes(digest.digest()[:8], "little")
        rng = np.random.default_rng([self.seed, clip_seed])
        return sorted(rng.choice(n, size=k, replace=False).tolist())
