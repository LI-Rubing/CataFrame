#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cataframe.selection import Selection, budget_k, select_floor_tree, select_tree_nofloor, select_uniform


def load_pool(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        indices = data
    elif isinstance(data, dict):
        indices = data.get("frame_indices", data.get("pool_frame_indices"))
        if indices is None:
            raise ValueError("pool JSON must contain frame_indices")
    else:
        raise TypeError("pool JSON must be a list or object")
    return np.asarray([int(x) for x in indices], dtype=np.int64)


def selection_to_dict(selection: Selection) -> dict:
    return {
        "schema_version": "cataframe-clean-v1",
        "method": selection.method,
        "video_id": selection.video_id,
        "rate_fps": selection.rate_fps,
        "k_budget": selection.k_budget,
        "actual_k": selection.actual_k,
        "frame_indices": selection.frame_indices,
        "timestamps_sec": selection.timestamps_sec,
        "dense_backbone_count": selection.dense_backbone_count,
        "anchor_pairs": selection.anchor_pairs,
        "flexible_pairs": selection.flexible_pairs,
        "eligible_pairs": selection.eligible_pairs,
        "selection_read_gt": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Select CataFrame frames without ground truth.")
    parser.add_argument("--pool", required=True, type=Path, help="JSON list or object containing frame_indices")
    parser.add_argument("--features", type=Path, help="feature directory for Ours/no-floor")
    parser.add_argument("--video-id", required=True, type=int)
    parser.add_argument("--duration-sec", required=True, type=float)
    parser.add_argument("--fps", required=True, type=float)
    parser.add_argument("--rate-fps", required=True, type=float)
    parser.add_argument("--method", required=True, choices=["uniform", "ours", "tree_nofloor"])
    parser.add_argument("--max-k", type=int, default=1024)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    pool = load_pool(args.pool)
    if args.method == "uniform":
        selection = select_uniform(args.video_id, pool, args.duration_sec, args.fps, args.rate_fps, args.max_k)
    elif args.method == "ours":
        if args.features is None:
            parser.error("--features is required for --method ours")
        selection = select_floor_tree(args.video_id, pool, args.features, args.duration_sec, args.fps, args.rate_fps, args.max_k)
    else:
        if args.features is None:
            parser.error("--features is required for --method tree_nofloor")
        selection = select_tree_nofloor(args.video_id, pool, args.features, args.duration_sec, args.fps, args.rate_fps, args.max_k)
    payload = selection_to_dict(selection)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
