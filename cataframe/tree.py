"""Feature normalization, distances, and the frozen coverage tree."""
from __future__ import annotations

import heapq

import numpy as np


def normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def pool_patch(raw: np.ndarray) -> np.ndarray:
    """Pool 16x16 DINO patch tokens into 4x4 region descriptors."""
    raw = np.asarray(raw)
    if raw.ndim != 4:
        raise ValueError(f"dino_patch must be (N,16,16,D), got {raw.shape}")
    n, h, w, d = raw.shape
    if (h, w) != (16, 16):
        raise ValueError(f"expected 16x16 patches, got {h}x{w}")
    pooled = normalize(raw.astype(np.float32).reshape(n, 4, 4, 4, 4, d).mean(axis=(2, 4)))
    if pooled.shape != (n, 4, 4, d):
        raise AssertionError(pooled.shape)
    return pooled


def pair_distances(cls: np.ndarray, patch: np.ndarray, positions: np.ndarray, mode: str = "frozen") -> np.ndarray:
    """Pairwise distances for consecutive real-frame leaves.

    The first and second members of each pair are compared separately, matching
    the temporal-pair protocol used by CataFrame.
    """
    cls = normalize(cls)
    patch = pool_patch(patch)
    positions = np.asarray(positions, dtype=np.int64)
    if positions.ndim == 1:
        if len(positions) == 0 or len(positions) % 2:
            raise ValueError("flat positions must contain an even, non-empty frame sequence")
        positions = positions.reshape(-1, 2)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions must have shape (pair_count, 2)")
    if np.any(positions < 0) or np.any(positions >= len(cls)):
        raise IndexError("position outside feature pool")

    g = cls[positions].reshape(-1, 2, cls.shape[-1])
    selected_patch = patch[positions]
    if mode == "frozen":
        # Preserve the exact tensor reshape used by the frozen reported runs.
        # The pooled (4,4,D) descriptor is flattened and viewed as (16,D).
        p = selected_patch.reshape(-1, 2, 16, patch.shape[-1])
    elif mode == "region":
        # Direct region-wise interpretation, not used by the frozen results.
        p = selected_patch
    else:
        raise ValueError("mode must be 'frozen' or 'region'")
    global_dist = np.zeros((len(g), len(g)), dtype=np.float64)
    patch_dist = global_dist.copy()
    for temporal_index in range(2):
        global_dist += np.clip((1 - g[:, temporal_index] @ g[:, temporal_index].T) / 2, 0, 1) / 2
        correlations = np.einsum("ird,jrd->ijr", p[:, temporal_index], p[:, temporal_index], optimize=True)
        values = np.clip((1 - correlations) / 2, 0, 1)
        patch_dist += (0.5 * np.median(values, axis=-1) + 0.5 * np.quantile(values, 0.9, axis=-1)) / 2
    result = 0.5 * global_dist + 0.5 * patch_dist
    np.fill_diagonal(result, 0.0)
    return result


def rescale_distance(dist: np.ndarray) -> tuple[np.ndarray, float]:
    mask = ~np.eye(len(dist), dtype=bool)
    positive = dist[mask]
    positive = positive[positive > 0]
    scale = float(np.quantile(positive, 0.95)) if len(positive) else 1.0
    return np.clip(dist / scale, 0, 1), scale


def coverage_tree(dist: np.ndarray, boundary: np.ndarray, target_nodes: int, lam: float = 0.0):
    """Adjacent sum-medoid tree with optional boundary preference."""
    dist = np.asarray(dist, dtype=np.float64)
    boundary = np.asarray(boundary, dtype=np.float64)
    n = len(dist)
    if not (1 <= target_nodes <= n):
        raise ValueError("target_nodes must be in [1,n]")
    if len(boundary) != n:
        raise ValueError("boundary length must match dist")

    nodes = {
        i: {"id": i, "start": i, "end": i + 1, "rep": i, "loss": float(lam * (1 - boundary[i]))}
        for i in range(n)
    }
    previous = {i: i - 1 for i in range(n)}
    following = {i: i + 1 for i in range(n)}
    previous[0] = None
    following[n - 1] = None
    heap: list = []
    trajectory = []
    next_id = n

    def candidate(left: int, right: int):
        start, end = nodes[left]["start"], nodes[right]["end"]
        cost = dist[start:end, start:end].sum(axis=0) + lam * (end - start) * (1 - boundary[start:end])
        representative = int(np.argmin(cost))
        merged = {
            "id": -1,
            "start": start,
            "end": end,
            "rep": start + representative,
            "loss": float(cost[representative]),
        }
        gain = merged["loss"] - nodes[left]["loss"] - nodes[right]["loss"]
        return gain, start, left, right, merged

    def push(left, right):
        if left is not None and right is not None:
            heapq.heappush(heap, candidate(left, right))

    for i in range(n - 1):
        push(i, i + 1)
    while len(nodes) > target_nodes:
        gain, _, left, right, merged = heapq.heappop(heap)
        if left not in nodes or right not in nodes or following[left] != right:
            continue
        before, after = previous[left], following[right]
        merged["id"] = next_id
        next_id += 1
        trajectory.append({"left": left, "right": right, "incremental_loss": float(gain), **merged})
        del nodes[left], nodes[right]
        merged_id = merged["id"]
        nodes[merged_id] = merged
        previous[merged_id] = before
        following[merged_id] = after
        if before is not None:
            following[before] = merged_id
        if after is not None:
            previous[after] = merged_id
        push(before, merged_id)
        push(merged_id, after)
    return sorted(nodes.values(), key=lambda node: node["start"]), trajectory


def exhaustive_coverage_tree(dist: np.ndarray, boundary: np.ndarray, target_nodes: int, lam: float = 0.0):
    """Exhaustive reference implementation used in tests."""
    dist = np.asarray(dist, dtype=np.float64)
    boundary = np.asarray(boundary, dtype=np.float64)
    n = len(dist)
    nodes = [
        {"id": i, "start": i, "end": i + 1, "rep": i, "loss": float(lam * (1 - boundary[i]))}
        for i in range(n)
    ]
    trajectory = []
    next_id = n
    while len(nodes) > target_nodes:
        candidates = []
        for i in range(len(nodes) - 1):
            left, right = nodes[i], nodes[i + 1]
            start, end = left["start"], right["end"]
            cost = dist[start:end, start:end].sum(axis=0) + lam * (end - start) * (1 - boundary[start:end])
            representative = int(np.argmin(cost))
            merged = {
                "id": next_id,
                "start": start,
                "end": end,
                "rep": start + representative,
                "loss": float(cost[representative]),
            }
            gain = merged["loss"] - left["loss"] - right["loss"]
            candidates.append((gain, start, merged, i))
        gain, _, merged, i = min(candidates, key=lambda item: (item[0], item[1]))
        trajectory.append({"left": nodes[i]["id"], "right": nodes[i + 1]["id"], "incremental_loss": gain, **merged})
        nodes[i : i + 2] = [merged]
        next_id += 1
    return nodes, trajectory
