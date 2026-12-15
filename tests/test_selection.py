import json
from pathlib import Path

import numpy as np

from cataframe.selection import budget_k, select_floor_tree, select_tree_nofloor, select_uniform
from cataframe.tree import coverage_tree, exhaustive_coverage_tree, pair_distances


def test_budget_rounds_to_even_and_caps():
    assert budget_k(10.0, 0.25) == 2
    assert budget_k(101.0, 0.25) == 24
    assert budget_k(10000.0, 0.25) == 1024


def test_lazy_tree_matches_exhaustive_reference():
    rng = np.random.default_rng(20261213)
    for n in (2, 7, 19):
        dist = rng.random((n, n))
        dist = (dist + dist.T) / 2
        np.fill_diagonal(dist, 0)
        boundary = rng.random(n)
        for target in {1, max(1, n // 2), n}:
            lazy, _ = coverage_tree(dist, boundary, target, 0.25)
            exhaustive, _ = exhaustive_coverage_tree(dist, boundary, target, 0.25)
            assert [(x["start"], x["end"], x["rep"], round(x["loss"], 12)) for x in lazy] == [
                (x["start"], x["end"], x["rep"], round(x["loss"], 12)) for x in exhaustive
            ]


def test_selections(tmp_path: Path):
    pool = np.arange(128, dtype=np.int64)
    duration = 120.0
    fps = 25.0
    uniform = select_uniform(1, pool, duration, fps, 0.25)
    assert uniform.actual_k == 30
    assert uniform.frame_indices == sorted(set(uniform.frame_indices))

    feature_dir = tmp_path
    rng = np.random.default_rng(20261215)
    cls = rng.normal(size=(128, 8)).astype(np.float32)
    patch = rng.normal(size=(128, 16, 16, 8)).astype(np.float32)
    np.save(feature_dir / "dino_cls.npy", cls, allow_pickle=False)
    np.save(feature_dir / "dino_patch.npy", patch, allow_pickle=False)

    ours = select_floor_tree(1, pool, feature_dir, duration, fps, 0.25)
    nofloor = select_tree_nofloor(1, pool, feature_dir, duration, fps, 0.25)
    assert ours.actual_k == nofloor.actual_k == 30
    for selection in (ours, nofloor):
        assert selection.frame_indices == sorted(set(selection.frame_indices))
        assert len(selection.frame_indices) == 30
        assert all(0 <= x < 128 for x in selection.frame_indices)
    assert ours.dense_backbone_count == 120
