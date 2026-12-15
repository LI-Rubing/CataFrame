"""Per-video frame selectors. These functions never read ground truth."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tree import coverage_tree, normalize, pair_distances, rescale_distance


@dataclass(frozen=True)
class Selection:
    method: str
    video_id: int
    rate_fps: float
    k_budget: int
    actual_k: int
    frame_indices: list[int]
    timestamps_sec: list[float]
    dense_backbone_count: int
    anchor_pairs: int = 0
    flexible_pairs: int = 0
    eligible_pairs: int = 0
    distance_scale: float | None = None


def budget_k(duration_sec: float, rate_fps: float, max_k: int = 1024) -> int:
    if duration_sec <= 0:
        raise ValueError("duration_sec must be positive")
    if rate_fps <= 0:
        raise ValueError("rate_fps must be positive")
    k = max(2, min(max_k, int(round(duration_sec * rate_fps))))
    if k % 2:
        k = max(2, k - 1)
    return k


def _uniform_positions(pool_count: int, k: int) -> np.ndarray:
    return np.rint(np.linspace(0, pool_count - 1, k)).astype(int)


def _fixed_backbone(pool_count: int, k0: int) -> np.ndarray:
    count = min(pool_count, 4 * k0)
    count -= count % 2
    return np.rint(np.linspace(0, pool_count - 1, count)).astype(int).reshape(-1, 2)


def select_uniform(video_id: int, pool_frame_indices: np.ndarray, duration_sec: float, fps: float, rate_fps: float, max_k: int = 1024) -> Selection:
    pool = np.asarray(pool_frame_indices, dtype=np.int64)
    if pool.ndim != 1:
        raise ValueError("pool_frame_indices must be one-dimensional")
    k = min(budget_k(duration_sec, rate_fps, max_k), len(pool))
    if k % 2:
        k = max(2, k - 1)
    positions = _uniform_positions(len(pool), k)
    selected = pool[positions]
    return Selection(
        method="uniform",
        video_id=video_id,
        rate_fps=rate_fps,
        k_budget=k,
        actual_k=len(selected),
        frame_indices=selected.tolist(),
        timestamps_sec=(selected / float(fps)).tolist(),
        dense_backbone_count=min(len(pool), 4 * budget_k(duration_sec, 0.25, max_k)) // 2 * 2,
    )


def _validate_features(feature_dir: Path, pool_count: int) -> tuple[np.ndarray, np.ndarray]:
    if not feature_dir.is_dir():
        raise FileNotFoundError(f"feature directory not found: {feature_dir}")
    cls = np.load(feature_dir / "dino_cls.npy", allow_pickle=False).astype(np.float32)
    patch = np.load(feature_dir / "dino_patch.npy", mmap_mode="r", allow_pickle=False)
    if len(cls) != pool_count:
        raise ValueError(f"DINO CLS count {len(cls)} != pool count {pool_count}")
    if len(patch) != pool_count:
        raise ValueError(f"DINO patch count {len(patch)} != pool count {pool_count}")
    return normalize(cls), patch


def select_floor_tree(
    video_id: int,
    pool_frame_indices: np.ndarray,
    feature_dir: str | Path,
    duration_sec: float,
    fps: float,
    rate_fps: float,
    max_k: int = 1024,
) -> Selection:
    pool = np.asarray(pool_frame_indices, dtype=np.int64)
    k = min(budget_k(duration_sec, rate_fps, max_k), len(pool))
    if k % 2:
        k = max(2, k - 1)
    m = k // 2
    uniform = _uniform_positions(len(pool), k)
    k0 = min(budget_k(duration_sec, 0.25, max_k), len(pool))
    backbone = _fixed_backbone(len(pool), k0)
    cls, patch = _validate_features(Path(feature_dir), len(pool))

    anchors = sorted(set(range(0, m, 2)) | {m - 1})
    anchor_positions = np.asarray([p for i in anchors for p in uniform[2 * i : 2 * i + 2]])
    anchor_intervals = [pool[uniform[2 * i : 2 * i + 2]].tolist() for i in anchors]
    eligible_mask = np.asarray(
        [all(pool[p[1]] < a or pool[p[0]] > z for a, z in anchor_intervals) for p in backbone],
        dtype=bool,
    )
    eligible = backbone[eligible_mask]
    flexible = m - len(anchors)
    eligible_rows = np.flatnonzero(eligible_mask)
    if flexible < 0:
        raise AssertionError("negative flexible-pair count")
    if flexible > len(eligible):
        raise ValueError(
            f"not enough non-overlapping dense pairs: need {flexible}, found {len(eligible)}"
        )

    dist_raw = pair_distances(cls, patch, backbone.ravel())
    dist = dist_raw[np.ix_(eligible_rows, eligible_rows)]
    dist, scale = rescale_distance(dist)
    if flexible == 0:
        cut, trajectory = [], []
    else:
        cut, trajectory = coverage_tree(dist, np.zeros(len(dist)), flexible, 0.0)
    leaves = [node["rep"] for node in cut]
    selected_pairs = eligible[leaves] if leaves else np.asarray([], dtype=np.int64).reshape(0, 2)
    selected = np.sort(np.concatenate([anchor_positions, selected_pairs.ravel()])).astype(np.int64)

    if len(selected) != k or len(set(selected.tolist())) != k:
        raise AssertionError("floor+Tree output is not unique and exactly K")
    if not np.all(np.isin(anchor_positions, selected)):
        raise AssertionError("protected anchor pair missing")
    return Selection(
        method="ours",
        video_id=video_id,
        rate_fps=rate_fps,
        k_budget=k,
        actual_k=len(selected),
        frame_indices=selected.tolist(),
        timestamps_sec=(selected / float(fps)).tolist(),
        dense_backbone_count=int(backbone.size),
        anchor_pairs=len(anchors),
        flexible_pairs=flexible,
        eligible_pairs=len(eligible),
        distance_scale=scale,
    )


def select_tree_nofloor(
    video_id: int,
    pool_frame_indices: np.ndarray,
    feature_dir: str | Path,
    duration_sec: float,
    fps: float,
    rate_fps: float,
    max_k: int = 1024,
) -> Selection:
    pool = np.asarray(pool_frame_indices, dtype=np.int64)
    k = min(budget_k(duration_sec, rate_fps, max_k), len(pool))
    if k % 2:
        k = max(2, k - 1)
    m = k // 2
    k0 = min(budget_k(duration_sec, 0.25, max_k), len(pool))
    backbone = _fixed_backbone(len(pool), k0)
    cls, patch = _validate_features(Path(feature_dir), len(pool))
    dist_raw = pair_distances(cls, patch, backbone.ravel())
    dist, scale = rescale_distance(dist_raw)
    cut, trajectory = coverage_tree(dist, np.zeros(len(dist)), m, 0.0)
    leaves = [node["rep"] for node in cut]
    selected = backbone[leaves].ravel()
    if len(selected) != k or len(set(selected.tolist())) != k:
        raise AssertionError("no-floor Tree output is not unique and exactly K")
    return Selection(
        method="tree_nofloor",
        video_id=video_id,
        rate_fps=rate_fps,
        k_budget=k,
        actual_k=len(selected),
        frame_indices=selected.tolist(),
        timestamps_sec=(selected / float(fps)).tolist(),
        dense_backbone_count=int(backbone.size),
        flexible_pairs=m,
        eligible_pairs=len(backbone) // 2,
        distance_scale=scale,
    )
