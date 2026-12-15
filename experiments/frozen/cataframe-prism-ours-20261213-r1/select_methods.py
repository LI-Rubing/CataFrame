#!/usr/bin/env python3
"""Generate PRISM and Ours selections from frozen val10 1-fps caches.

No GT file is opened here. GT is read only after SELECTIONS_FROZEN.json is written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import time

import numpy as np
from sklearn.cluster import KMeans

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_FEATURE_ROOT = pathlib.Path(
    "@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212/bench_8gpu_32b_selectors/feature_cache"
)


def rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if len(values) <= 1:
        return np.zeros(len(values), dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, len(values))
    return ranks


def normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def even_uniform_positions(n: int, k: int) -> np.ndarray:
    positions = np.rint(np.linspace(0, n - 1, k)).astype(np.int64)
    positions = np.unique(positions)
    if len(positions) != k:
        raise RuntimeError(f"uniform positions not unique: n={n} k={k} unique={len(positions)}")
    return positions


def select_prism(
    dino: np.ndarray,
    clip: np.ndarray,
    query_scores: np.ndarray,
    k: int,
) -> tuple[list[int], dict]:
    """PRISM-style weighted facility-location mixture.

    F(S) = sum_i w_i max_{s in S} sim(s, i), with w_i derived from
    frozen query relevance and a small marginal novelty term to avoid
    selecting near-duplicate coverage representatives.
    """
    n = len(dino)
    dino = normalize_rows(dino)
    clip = normalize_rows(clip)
    qr = rank01(query_scores)
    weights = 0.20 + qr
    similarity = np.clip(0.65 * (dino @ dino.T) + 0.35 * (clip @ clip.T), 0.0, 1.0).astype(np.float32)
    direct = similarity @ weights
    direct /= max(float(direct.max()), 1e-8)
    covered = np.zeros(n, dtype=np.float64)
    available = np.ones(n, dtype=bool)
    selected: list[int] = []
    while len(selected) < k:
        gain = np.maximum(similarity - covered[None, :], 0.0) @ weights
        gain /= max(float(gain.max()), 1e-8)
        if selected:
            redundancy = similarity[:, selected].max(axis=1)
        else:
            redundancy = np.zeros(n, dtype=np.float64)
        score = gain + 0.12 * direct + 0.08 * (1.0 - redundancy) + 0.02 * qr
        score[~available] = -np.inf
        best = int(np.argmax(score))
        selected.append(best)
        available[best] = False
        covered = np.maximum(covered, similarity[best])
    selected = sorted(selected)
    return selected, {
        "family": "PRISM-weighted-facility-location",
        "visual_similarity": "0.65*DINOv2-cosine + 0.35*CLIP-cosine",
        "query_weight": "0.20 + rank(frozen BLIP-ITM score)",
        "selected_direct_query_mean": float(qr[selected].mean()),
        "selected_novelty_mean": float(np.mean([1.0 - (similarity[i, selected[:j]].max() if j else 0.0) for j, i in enumerate(selected)])),
    }


def select_ours(
    dino: np.ndarray,
    clip: np.ndarray,
    query_scores: np.ndarray,
    timestamps: np.ndarray,
    duration_sec: float,
    dino_change: np.ndarray,
    clip_change: np.ndarray,
    pixel_change: np.ndarray,
    quality: np.ndarray,
    k: int,
) -> tuple[list[int], dict]:
    """Coverage-safe recurrence- and transition-aware evidence pairs.

    Even-ranked uniform anchors remain fixed. Only the odd frame of a temporal
    pair can move inside a window that preserves the uniform maximum gap.
    Half of those odd slots are replaced using query evidence, transition
    evidence, frame quality, and a time-separated visual-cluster bonus.
    """
    n = len(dino)
    base = even_uniform_positions(n, k)
    base_times = np.asarray(timestamps, dtype=np.float64)[base]
    g0 = max(float(base_times[0]), float(duration_sec - base_times[-1]), float(np.max(np.diff(base_times))))
    dino_n = normalize_rows(dino)
    clip_n = normalize_rows(clip)
    q = rank01(query_scores)
    dc = rank01(dino_change)
    cc = rank01(clip_change)
    pc = rank01(pixel_change)
    qu = rank01(quality)
    event = np.maximum.reduce([dc, cc, pc])

    n_clusters = min(6, max(2, k // 16), n)
    labels = KMeans(n_clusters=n_clusters, random_state=0, n_init=10).fit_predict(dino_n)
    even_anchors = base[::2][:-1]  # fixed left members of all internal pairs
    fixed_counts = np.bincount(labels[even_anchors], minlength=n_clusters)
    fixed_positions = {c: even_anchors[labels[even_anchors] == c].tolist() for c in range(n_clusters)}

    odd_choices: list[int] = []
    slot_rows = []
    internal_pairs = k // 2 - 1
    for pair_idx in range(internal_pairs):
        left = int(base[2 * pair_idx])
        anchor = int(base[2 * pair_idx + 1])
        right = int(base[2 * pair_idx + 2])
        candidates_all = np.arange(left + 1, right, dtype=np.int64)
        left_time = float(timestamps[left])
        right_time = float(timestamps[right])
        candidates = np.asarray([
            p for p in candidates_all
            if float(timestamps[p]) - left_time <= g0 + 1e-9
            and right_time - float(timestamps[p]) <= g0 + 1e-9
        ], dtype=np.int64)
        if anchor not in candidates:
            candidates = np.unique(np.concatenate([candidates, np.asarray([anchor], dtype=np.int64)]))
        low, high = int(candidates.min()), int(candidates.max())

        recurrence = np.zeros(len(candidates), dtype=np.float64)
        for j, candidate in enumerate(candidates):
            cluster = int(labels[candidate])
            count_bonus = 1.0 / (1.0 + fixed_counts[cluster])
            same = fixed_positions[cluster]
            time_gap = max((abs(candidate - p) for p in same), default=n)
            recurrence[j] = 0.65 * count_bonus + 0.35 * min(1.0, time_gap / max(1, n - 1))

        pair_dino = np.clip(1.0 - np.sum(dino_n[candidates] * dino_n[left], axis=1), 0.0, 1.0)
        pair_clip = np.clip(1.0 - np.sum(clip_n[candidates] * clip_n[left], axis=1), 0.0, 1.0)
        pair_combo = 0.6 * pair_dino + 0.4 * pair_clip
        pair_change = rank01(pair_combo)
        consensus = np.minimum(q[candidates], event[candidates])
        scale = 0.28 * q[candidates] + 0.20 * event[candidates] + 0.14 * qu[candidates]
        scale += 0.13 * recurrence + 0.15 * pair_change + 0.10 * consensus
        best_j = int(np.argmax(scale))
        best = int(candidates[best_j])

        cluster = int(labels[anchor])
        anchor_recurrence = 0.65 / (1.0 + fixed_counts[cluster])
        same = fixed_positions[cluster]
        anchor_time_gap = max((abs(anchor - p) for p in same), default=n)
        anchor_recurrence += 0.35 * min(1.0, anchor_time_gap / max(1, n - 1))
        anchor_pair_combo = 0.6 * (1.0 - float(np.dot(dino_n[anchor], dino_n[left])))
        anchor_pair_combo += 0.4 * (1.0 - float(np.dot(clip_n[anchor], clip_n[left])))
        anchor_pair_change = min(1.0, anchor_pair_combo / max(float(pair_combo.max()), 1e-8))
        anchor_score = (
            0.28 * q[anchor] + 0.20 * event[anchor] + 0.14 * qu[anchor]
            + 0.13 * anchor_recurrence + 0.15 * anchor_pair_change
            + 0.10 * min(q[anchor], event[anchor])
        )
        odd_choices.append(best)
        slot_rows.append({
            "pair_index": pair_idx,
            "left_fixed": left,
            "uniform_odd": anchor,
            "right_fixed": right,
            "allowed": [low, high],
            "selected_odd": best,
            "score": float(scale[best_j]),
            "uniform_score": float(anchor_score),
            "gain": float(scale[best_j] - anchor_score),
        })

    # Move only the highest-gain half of internal odd slots. The final endpoint
    # pair and the fixed even anchors preserve coverage under every move.
    candidate_slots = sorted(slot_rows, key=lambda row: row["gain"], reverse=True)
    replace_count = max(0, len(candidate_slots) // 2)
    replace_ids = {row["pair_index"] for row in candidate_slots[:replace_count] if row["gain"] > 0}
    odd_final = []
    for row in slot_rows:
        odd_final.append(row["selected_odd"] if row["pair_index"] in replace_ids else row["uniform_odd"])
    odd_final.append(int(base[-1]))
    selected = []
    for pair_idx in range(k // 2):
        selected.extend([int(base[2 * pair_idx]), int(odd_final[pair_idx])])
    selected = sorted(selected)
    if len(selected) != k or len(set(selected)) != k:
        raise RuntimeError(f"Ours selection invalid: k={k} unique={len(set(selected))}")
    if selected[0] != 0 or selected[-1] != n - 1:
        raise RuntimeError("Ours endpoints were not preserved")
    for row in slot_rows:
        row["replaced"] = row["pair_index"] in replace_ids
    return selected, {
        "family": "CataFrame-recurrence-transition-evidence-pairs",
        "uniform_max_gap": g0,
        "selected_max_gap": max(float(timestamps[selected[0]]), float(duration_sec - timestamps[selected[-1]]), float(np.max(np.diff(np.asarray(timestamps)[selected])))),
        "replaced_internal_pairs": len(replace_ids),
        "internal_pairs": internal_pairs,
        "replace_fraction_of_all_frames": (2 * len(replace_ids)) / k,
        "visual_clusters": n_clusters,
        "cluster_sizes": np.bincount(labels, minlength=n_clusters).tolist(),
        "slots": slot_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_root", default=str(DEFAULT_FEATURE_ROOT))
    args = ap.parse_args()
    feature_root = pathlib.Path(args.feature_root)
    manifest = json.loads((HERE / "manifests/val10_manifest.json").read_text())
    pixel_rows: dict[int, dict[int, dict]] = {v["video_id"]: {} for v in manifest["videos"]}
    with (HERE / "audit/candidate_pixel_feature_statistics.csv").open() as f:
        for row in csv.DictReader(f):
            vid = int(row["video_id"])
            pos = int(row["pool_position"])
            pixel_rows[vid][pos] = row

    selection_paths = []
    for video in manifest["videos"]:
        vid = int(video["video_id"])
        meta = json.loads((HERE / f"pool_meta/vid_{vid}/meta.json").read_text())
        vroot = feature_root / f"vid_{vid}"
        dino = np.load(vroot / "dinov2.npy", allow_pickle=False)
        clip = np.load(vroot / "clip_l14_336.npy", allow_pickle=False)
        query = np.load(vroot / "blip/blip_itm_scores.npy", allow_pickle=False)
        n = len(dino)
        if len(meta["frame_indices"]) != n or len(query) != n:
            raise RuntimeError(f"pool length mismatch vid={vid}")
        target_k = max(2, min(1024, int(round(video["duration_sec"] * 0.25))))
        if target_k % 2:
            target_k -= 1
        if target_k % 2:
            target_k -= 1

        rows = [pixel_rows[vid][i] for i in range(n)]
        def field(name, default=0.0):
            return np.asarray([float(row[name]) if row.get(name) not in (None, "") else default for row in rows], dtype=np.float64)
        dino_change = field("dino_adjacent_cosine_distance")
        clip_change = field("clip_adjacent_cosine_distance")
        pixel_change = 0.6 * field("brightness_centered_mae") + 0.4 * field("top_tile_change_share")
        quality = rank01(field("sharpness")) - rank01(field("glare_fraction"))

        t0 = time.perf_counter()
        uniform_pos = even_uniform_positions(n, target_k).tolist()
        uniform_stats = {"family": "uniform-common-1fps-pool"}
        prism_pos, prism_stats = select_prism(dino, clip, query, target_k)
        ours_pos, ours_stats = select_ours(
            dino, clip, query, np.asarray(meta["frame_timestamps_sec"], dtype=np.float64), video["duration_sec"],
            dino_change, clip_change, pixel_change, quality, target_k,
        )

        methods = {
            "uniform_pool": (uniform_pos, uniform_stats),
            "prism_fl": (prism_pos, prism_stats),
            "ours": (ours_pos, ours_stats),
        }
        for method, (positions, stats) in methods.items():
            if len(positions) != target_k or len(set(positions)) != target_k or positions != sorted(positions):
                raise RuntimeError(f"{method} invalid vid={vid} k={target_k} positions={len(positions)}")
            selected_source = [int(meta["frame_indices"][p]) for p in positions]
            selected_times = [float(meta["frame_timestamps_sec"][p]) for p in positions]
            path = HERE / "selections" / f"{method}__k{target_k}__vid{vid}.json"
            record = {
                "schema_version": "cataframe-prism-ours-r1",
                "video_id": vid,
                "method": method,
                "k": target_k,
                "candidate_count": n,
                "selected_pool_positions": positions,
                "selected_source_frame_indices": selected_source,
                "timestamps_sec": selected_times,
                "temporal_pairs": [selected_source[i:i + 2] for i in range(0, len(selected_source), 2)],
                "gt_conditioned": False,
                "oracle_diagnostic": False,
                "stats": stats,
            }
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
            os.replace(tmp, path)
            selection_paths.append(path)
        print(f"SELECTED vid={vid} k={target_k} n={n} select_sec={time.perf_counter()-t0:.3f}", flush=True)

    frozen = {
        "status": "frozen",
        "created_unix": time.time(),
        "scope": "val10 PRISM/Ours/Uniform from common frozen 1fps candidate pool",
        "methods": ["uniform_pool", "prism_fl", "ours"],
        "videos": [v["video_id"] for v in manifest["videos"]],
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(selection_paths)
        },
        "gt_loaded": False,
    }
    frozen_path = HERE / "audit/SELECTIONS_FROZEN.json"
    freeze_tmp = frozen_path.with_suffix(".tmp")
    freeze_tmp.write_text(json.dumps(frozen, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    os.replace(freeze_tmp, frozen_path)

    for path in selection_paths:
        selection = json.loads(path.read_text())
        job_id = f"PRISM_OURS__{selection['method']}__k{selection['k']}__vid{selection['video_id']}"
        job = {
            "job_id": job_id,
            "phase": "PRISM_OURS",
            "method": selection["method"],
            "video_id": selection["video_id"],
            "selection_path": f"@@CATAFRAME_RUNS_ROOT@@/cataframe-prism-ours-20261213-r1/selections/{path.name}",
            "priority": 0 if selection["method"] == "uniform_pool" else 1,
            "attempt": 1,
        }
        job_path = HERE / "jobs" / f"{job_id}.json"
        if not job_path.exists():
            job_path.write_text(json.dumps(job, indent=2) + "\n")
    print(f"FROZEN {frozen_path} selections={len(selection_paths)} jobs={len(list((HERE/'jobs').glob('*.json')))}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
