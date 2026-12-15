#!/usr/bin/env python3
"""CPU-only prototype for CataFrame-TES temporal evidence selection.

The selector reads only frozen frame features and timestamps. GT intervals are
loaded after all selections have been generated, and only for post-hoc audit.
No model inference, GPU work, network access, downloads, or test data are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("MPLCONFIGDIR", "@@CATAFRAME_RUNS_ROOT@@/cataframe-tes-mpl")

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
FEATURE_CSV = REPO / "cataframe-rel4-launch-20261212/val10_evidence_analysis_r1/artifacts/candidate_pixel_feature_statistics.csv"
GT_JSON = REPO / "cataframe-chapter3-evidence-20261212-r1/audit/gt_target_instances.json"
VAL_MANIFEST = REPO / "cataframe-chapter3-evidence-20261212-r1/manifests/val10_manifest.json"
OUT = ROOT / "audit"
SEL_OUT = ROOT / "selections"

BUDGETS = (64, 128)
SKELETON_FRACTION = 0.30
RECURRENCE_DISTANCE_WEIGHT = 0.20
EVENT_SCORE_WEIGHTS = {
    "dino_change": 0.45,
    "clip_change": 0.20,
    "pixel_change": 0.15,
    "tile_change": 0.10,
    "quality": 0.10,
    "glare_penalty": 0.15,
}
# Post-hoc audit thresholds. They never enter selection.
BOUNDARY_TOLERANCES_SEC = (2.0, 5.0)

FORBIDDEN_SELECTOR_FIELDS = {
    "original_phase",
    "class_id",
    "nearest_gt_boundary_sec",
}


@dataclass(frozen=True)
class FrameSignal:
    video_id: int
    pool_position: int
    time_sec: float
    source_frame_index: int
    pixel_mae: float
    brightness_centered_mae: float
    sharpness: float
    glare_fraction: float
    top_tile_change_share: float
    dino_adjacent_cosine_distance: float
    clip_adjacent_cosine_distance: float


@dataclass
class PairUnit:
    pair_id: int
    pool_positions: tuple[int, int]
    source_frame_indices: tuple[int, int]
    timestamps_sec: tuple[float, float]
    reason: str
    event_id: int | None = None
    event_score: float = 0.0


@dataclass
class Selection:
    method: str
    k: int
    video_id: int
    duration_sec: float
    pairs: list[PairUnit]
    select_sec: float

    @property
    def pool_positions(self) -> list[int]:
        return [p for pair in self.pairs for p in pair.pool_positions]

    @property
    def source_frame_indices(self) -> list[int]:
        return [p for pair in self.pairs for p in pair.source_frame_indices]

    @property
    def timestamps_sec(self) -> list[float]:
        return [p for pair in self.pairs for p in pair.timestamps_sec]

    def to_json(self, frames: list[FrameSignal]) -> dict:
        selected = self.pool_positions
        times = self.timestamps_sec
        gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        max_gap_including_edges = max(
            [times[0], self.duration_sec - times[-1], *gaps]
        ) if times else self.duration_sec
        return {
            "schema_version": "cataframe-tes-cpu-prototype-r1",
            "method": self.method,
            "k": self.k,
            "video_id": self.video_id,
            "duration_sec": self.duration_sec,
            "selection_input": {
                "candidate_pool": "frozen val10 1fps feature pool",
                "features": list(EVENT_SCORE_WEIGHTS),
                "gt_conditioned": False,
                "oracle_diagnostic": False,
            },
            "selected_pool_positions": selected,
            "selected_source_frame_indices": self.source_frame_indices,
            "timestamps_sec": times,
            "temporal_pairs": [
                {
                    "pair_id": pair.pair_id,
                    "pool_positions": list(pair.pool_positions),
                    "source_frame_indices": list(pair.source_frame_indices),
                    "timestamps_sec": list(pair.timestamps_sec),
                    "native_adjacent": pair.pool_positions[1] == pair.pool_positions[0] + 1,
                    "reason": pair.reason,
                    "event_id": pair.event_id,
                    "event_score": round(pair.event_score, 6),
                }
                for pair in self.pairs
            ],
            "stats": {
                "requested_k": self.k,
                "actual_k": len(selected),
                "unique_k": len(set(selected)),
                "pair_count": len(self.pairs),
                "pair_safe_even_k": len(selected) % 2 == 0,
                "all_pairs_native_adjacent": all(
                    pair.pool_positions[1] == pair.pool_positions[0] + 1
                    for pair in self.pairs
                ),
                "endpoint_covered": bool(times and times[0] == frames[0].time_sec and times[-1] == frames[-1].time_sec),
                "max_gap_including_edges_sec": max_gap_including_edges,
                "select_sec": self.select_sec,
            },
        }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_float(value: str, default: float = 0.0) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def load_selector_signals(path: Path) -> dict[int, list[FrameSignal]]:
    """Load only selector-safe columns; GT-bearing columns are never materialized."""
    grouped: dict[int, list[FrameSignal]] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("feature CSV has no header")
        missing = FORBIDDEN_SELECTOR_FIELDS.intersection(reader.fieldnames)
        if missing:
            # Their presence is expected in the frozen source file; the loader
            # below still refuses to copy them into selector records.
            pass
        for row in reader:
            signal = FrameSignal(
                video_id=int(row["video_id"]),
                pool_position=int(row["pool_position"]),
                time_sec=finite_float(row["time_sec"]),
                source_frame_index=int(row["source_frame_index"]),
                pixel_mae=finite_float(row["pixel_mae"]),
                brightness_centered_mae=finite_float(row["brightness_centered_mae"]),
                sharpness=finite_float(row["sharpness"]),
                glare_fraction=finite_float(row["glare_fraction"]),
                top_tile_change_share=finite_float(row["top_tile_change_share"]),
                dino_adjacent_cosine_distance=finite_float(row["dino_adjacent_cosine_distance"]),
                clip_adjacent_cosine_distance=finite_float(row["clip_adjacent_cosine_distance"]),
            )
            grouped.setdefault(signal.video_id, []).append(signal)
    for video_id, frames in grouped.items():
        frames.sort(key=lambda frame: frame.pool_position)
        positions = [frame.pool_position for frame in frames]
        if positions != list(range(len(frames))):
            raise ValueError(f"video {video_id}: pool positions are not contiguous")
        if any(b.time_sec <= a.time_sec for a, b in zip(frames, frames[1:])):
            raise ValueError(f"video {video_id}: timestamps are not strictly increasing")
    return grouped


def robust_standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    median = float(np.median(values))
    q25, q75 = np.quantile(values, [0.25, 0.75])
    scale = max(float(q75 - q25), 1e-8)
    return np.clip((values - median) / scale, -4.0, 4.0)


def event_scores(frames: list[FrameSignal]) -> np.ndarray:
    dino = robust_standardize(np.asarray([f.dino_adjacent_cosine_distance for f in frames]))
    clip = robust_standardize(np.asarray([f.clip_adjacent_cosine_distance for f in frames]))
    pixel = robust_standardize(np.asarray([f.pixel_mae for f in frames]))
    bright = robust_standardize(np.asarray([f.brightness_centered_mae for f in frames]))
    tile = robust_standardize(np.asarray([f.top_tile_change_share for f in frames]))
    sharpness = robust_standardize(np.log1p(np.asarray([f.sharpness for f in frames])))
    glare = robust_standardize(np.asarray([f.glare_fraction for f in frames]))
    raw = (
        EVENT_SCORE_WEIGHTS["dino_change"] * dino
        + EVENT_SCORE_WEIGHTS["clip_change"] * clip
        + EVENT_SCORE_WEIGHTS["pixel_change"] * (0.5 * pixel + 0.5 * bright)
        + EVENT_SCORE_WEIGHTS["tile_change"] * tile
        + EVENT_SCORE_WEIGHTS["quality"] * sharpness
        - EVENT_SCORE_WEIGHTS["glare_penalty"] * np.maximum(glare, 0)
    )
    smoothed = np.convolve(raw, np.asarray([0.2, 0.6, 0.2]), mode="same")
    if len(smoothed):
        smoothed[0] = -np.inf
        smoothed[-1] = -np.inf
    return smoothed


def event_proposals(frames: list[FrameSignal], scores: np.ndarray) -> list[int]:
    n = len(frames)
    if n < 5:
        return []
    min_sep = max(2, int(round(n / 96)))
    max_count = max(12, min(80, n // 3))
    order = sorted(range(1, n - 1), key=lambda i: (-float(scores[i]), i))
    chosen: list[int] = []
    for idx in order:
        if not math.isfinite(float(scores[idx])):
            continue
        if all(abs(idx - old) >= min_sep for old in chosen):
            chosen.append(idx)
            if len(chosen) >= max_count:
                break
    return chosen


def choose_unused_pair(frames: list[FrameSignal], target: float, used: set[int]) -> tuple[int, int] | None:
    n = len(frames)
    if n < 2 or len(used) > n - 2:
        return None
    starts = range(0, n - 1)
    ordered = sorted(starts, key=lambda s: (abs((s + 0.5) - target), -s))
    for start in ordered:
        if start not in used and start + 1 not in used:
            return start, start + 1
    return None


def add_pair(
    frames: list[FrameSignal],
    pairs: list[PairUnit],
    used: set[int],
    target: float,
    reason: str,
    event_id: int | None = None,
    score: float = 0.0,
) -> bool:
    found = choose_unused_pair(frames, target, used)
    if found is None:
        return False
    start, end = found
    pair = PairUnit(
        pair_id=len(pairs),
        pool_positions=(start, end),
        source_frame_indices=(frames[start].source_frame_index, frames[end].source_frame_index),
        timestamps_sec=(frames[start].time_sec, frames[end].time_sec),
        reason=reason,
        event_id=event_id,
        event_score=float(score),
    )
    pairs.append(pair)
    used.update((start, end))
    return True


def skeleton_targets(n: int, units: int) -> list[float]:
    if units <= 1:
        return [0.0]
    targets = np.linspace(0.0, n - 1.0, units).tolist()
    targets[0] = 0.0
    targets[-1] = n - 1.0
    return targets


def base_pairs(frames: list[FrameSignal], k: int) -> tuple[list[PairUnit], set[int], np.ndarray, list[int]]:
    units = k // 2
    skeleton_units = max(2, min(units, int(round(units * SKELETON_FRACTION))))
    pairs: list[PairUnit] = []
    used: set[int] = set()
    for target in skeleton_targets(len(frames), skeleton_units):
        add_pair(frames, pairs, used, target, "skeleton")
    scores = event_scores(frames)
    proposals = event_proposals(frames, scores)
    return pairs, used, scores, proposals


def fill_with_skeleton(frames: list[FrameSignal], pairs: list[PairUnit], used: set[int], target_units: int) -> None:
    for target in skeleton_targets(len(frames), target_units):
        if len(pairs) >= target_units:
            break
        add_pair(frames, pairs, used, target, "fill_skeleton")
    cursor = 0
    while len(pairs) < target_units and cursor < len(frames):
        add_pair(frames, pairs, used, cursor, "fill_skeleton")
        cursor += 1


def ordered_event_proposals(
    proposals: list[int], scores: np.ndarray, frames: list[FrameSignal], recurrence_guard: bool
) -> list[int]:
    remaining = list(proposals)
    ordered: list[int] = []
    while remaining:
        if recurrence_guard and ordered:
            duration = max(frames[-1].time_sec - frames[0].time_sec, 1e-8)
            def marginal(idx: int) -> float:
                separation = min(abs(frames[idx].time_sec - frames[j].time_sec) for j in ordered) / duration
                return float(scores[idx]) + RECURRENCE_DISTANCE_WEIGHT * min(separation, 0.25)
            best = max(remaining, key=lambda idx: (marginal(idx), -idx))
        else:
            best = max(remaining, key=lambda idx: (float(scores[idx]), -idx))
        ordered.append(best)
        remaining.remove(best)
    return ordered


def packet_packets(
    frames: list[FrameSignal], scores: np.ndarray, proposals: list[int], recurrence_guard: bool
) -> list[dict]:
    offset = max(2, min(8, int(round(len(frames) / 128))))
    packets: list[dict] = []
    for event_id, peak in enumerate(ordered_event_proposals(proposals, scores, frames, recurrence_guard)):
        targets = (peak - offset, peak, peak + offset)
        packets.append({
            "event_id": event_id,
            "peak": peak,
            "targets": targets,
            "score": float(sum(scores[max(0, min(len(frames) - 1, t))] for t in targets)),
        })
    return packets


def select_skeleton(frames: list[FrameSignal], k: int) -> Selection:
    start = time.perf_counter()
    if k % 2 or k > len(frames):
        raise ValueError("K must be even and no larger than the candidate pool")
    pairs, used, _scores, _proposals = base_pairs(frames, k)
    fill_with_skeleton(frames, pairs, used, k // 2)
    pairs.sort(key=lambda pair: pair.pool_positions)
    for pair_id, pair in enumerate(pairs):
        pair.pair_id = pair_id
    return Selection("skeleton", k, frames[0].video_id, frames[-1].time_sec, pairs, time.perf_counter() - start)


def select_event_packets(frames: list[FrameSignal], k: int, recurrence_guard: bool) -> Selection:
    start = time.perf_counter()
    if k % 2 or k > len(frames):
        raise ValueError("K must be even and no larger than the candidate pool")
    method = "tes_recurrence" if recurrence_guard else "packet_global"
    pairs, used, scores, proposals = base_pairs(frames, k)
    units = k // 2
    packets = packet_packets(frames, scores, proposals, recurrence_guard)
    for packet in packets:
        if len(pairs) + 3 > units:
            break
        pending: list[tuple[int, int]] = []
        trial_used = set(used)
        ok = True
        reasons = ("event_left", "event_center", "event_right")
        for target, reason in zip(packet["targets"], reasons):
            found = choose_unused_pair(frames, target, trial_used)
            if found is None:
                ok = False
                break
            pending.append(found)
            trial_used.update(found)
        if not ok:
            continue
        for (pool_start, pool_end), reason in zip(pending, reasons):
            pair = PairUnit(
                pair_id=len(pairs),
                pool_positions=(pool_start, pool_end),
                source_frame_indices=(
                    frames[pool_start].source_frame_index,
                    frames[pool_end].source_frame_index,
                ),
                timestamps_sec=(frames[pool_start].time_sec, frames[pool_end].time_sec),
                reason=reason,
                event_id=int(packet["event_id"]),
                event_score=float(packet["score"]),
            )
            pairs.append(pair)
            used.update((pool_start, pool_end))
    # Fill remaining pair slots with high-scoring event centers, then the skeleton.
    for peak in ordered_event_proposals(proposals, scores, frames, recurrence_guard):
        if len(pairs) >= units:
            break
        add_pair(frames, pairs, used, peak, "fill_event_center", event_id=None, score=float(scores[peak]))
    fill_with_skeleton(frames, pairs, used, units)
    pairs.sort(key=lambda pair: pair.pool_positions)
    for pair_id, pair in enumerate(pairs):
        pair.pair_id = pair_id
        pair.reason = pair.reason if pair.reason.startswith("event_") else pair.reason
    return Selection(method, k, frames[0].video_id, frames[-1].time_sec, pairs, time.perf_counter() - start)


def select_uniform(frames: list[FrameSignal], k: int) -> Selection:
    start = time.perf_counter()
    if k % 2 or k > len(frames):
        raise ValueError("K must be even and no larger than the candidate pool")
    positions = np.linspace(0, len(frames) - 1, k, dtype=int).tolist()
    if len(set(positions)) != k:
        raise ValueError("uniform selector produced duplicate positions")
    pairs: list[PairUnit] = []
    for pair_id, offset in enumerate(range(0, k, 2)):
        a, b = positions[offset], positions[offset + 1]
        pairs.append(PairUnit(
            pair_id=pair_id,
            pool_positions=(a, b),
            source_frame_indices=(frames[a].source_frame_index, frames[b].source_frame_index),
            timestamps_sec=(frames[a].time_sec, frames[b].time_sec),
            reason="uniform",
        ))
    return Selection("uniform", k, frames[0].video_id, frames[-1].time_sec, pairs, time.perf_counter() - start)


def validate_selection(selection: Selection) -> None:
    positions = selection.pool_positions
    if len(positions) != selection.k:
        raise AssertionError(f"{selection.method}: selected {len(positions)} != K")
    if len(set(positions)) != len(positions):
        raise AssertionError(f"{selection.method}: duplicate frames")
    if len(positions) % 2:
        raise AssertionError(f"{selection.method}: odd K")
    if selection.method != "uniform":
        for pair in selection.pairs:
            if pair.pool_positions[1] != pair.pool_positions[0] + 1:
                raise AssertionError(f"{selection.method}: non-native pair {pair.pool_positions}")
    if positions != sorted(positions):
        raise AssertionError(f"{selection.method}: positions are not chronological")
    if len(selection.pairs) and selection.timestamps_sec[0] != 0.0:
        raise AssertionError(f"{selection.method}: start endpoint missing")


def nearest(values: np.ndarray, target: float) -> float | None:
    return float(np.min(np.abs(values - target))) if len(values) else None


def audit_instances(selections: list[Selection], gt: dict[str, list[dict]], video_audit: list[dict]) -> list[dict]:
    rows: list[dict] = []
    video_stats = {(row["method"], row["k"], row["video_id"]): row for row in video_audit}
    for selection in selections:
        values = np.asarray(selection.timestamps_sec, dtype=np.float64)
        for inst in gt[str(selection.video_id)]:
            start, end = float(inst["start_sec"]), float(inst["end_sec"])
            inside = values[(values >= start) & (values < end)]
            start_2 = bool(np.any(np.abs(values - start) <= 2.0))
            end_2 = bool(np.any(np.abs(values - end) <= 2.0))
            start_5 = bool(np.any(np.abs(values - start) <= 5.0))
            end_5 = bool(np.any(np.abs(values - end) <= 5.0))
            row = {
                "method": selection.method,
                "k": selection.k,
                "video_id": selection.video_id,
                "target_instance": inst["target_instance"],
                "class_id": inst["class_id"],
                "original_phase": inst["original_phase"],
                "repeated_rel4": inst["repeated_rel4"],
                "repeated_original_phase": inst["repeated_original_phase"],
                "start_sec": start,
                "end_sec": end,
                "duration_sec": inst["duration_sec"],
                "selected_inside_n": len(inside),
                "zero_selected": len(inside) == 0,
                "inside_ge2": len(inside) >= 2,
                "inside_ge4": len(inside) >= 4,
                "nearest_start_sec": nearest(values, start),
                "nearest_end_sec": nearest(values, end),
                "start_within_2s": start_2,
                "end_within_2s": end_2,
                "both_boundaries_2s": start_2 and end_2,
                "start_within_5s": start_5,
                "end_within_5s": end_5,
                "both_boundaries_5s": start_5 and end_5,
                "packet_proxy_5s": len(inside) >= 2 and start_5 and end_5,
                "video_max_gap_sec": video_stats[(selection.method, selection.k, selection.video_id)]["max_gap_including_edges_sec"],
            }
            rows.append(row)
    return rows


def summarize(instance_rows: list[dict], video_rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    groups = sorted({(r["method"], r["k"]) for r in instance_rows}, key=lambda x: (x[0], x[1]))
    for method, k in groups:
        rows = [r for r in instance_rows if r["method"] == method and r["k"] == k]
        videos = [r for r in video_rows if r["method"] == method and r["k"] == k]
        genuine_repeats = [r for r in rows if r["repeated_original_phase"]]
        rel4_repeats = [r for r in rows if r["repeated_rel4"]]
        out.append({
            "method": method,
            "k": k,
            "instances": len(rows),
            "zero_selected": sum(r["zero_selected"] for r in rows),
            "inside_ge2": sum(r["inside_ge2"] for r in rows),
            "inside_ge4": sum(r["inside_ge4"] for r in rows),
            "both_boundaries_2s": sum(r["both_boundaries_2s"] for r in rows),
            "both_boundaries_5s": sum(r["both_boundaries_5s"] for r in rows),
            "packet_proxy_5s": sum(r["packet_proxy_5s"] for r in rows),
            "mean_nearest_start_sec": statistics.mean(r["nearest_start_sec"] for r in rows),
            "mean_nearest_end_sec": statistics.mean(r["nearest_end_sec"] for r in rows),
            "mean_video_max_gap_sec": statistics.mean(r["max_gap_including_edges_sec"] for r in videos),
            "genuine_repeat_instances": len(genuine_repeats),
            "genuine_repeat_inside_ge2": sum(r["inside_ge2"] for r in genuine_repeats),
            "genuine_repeat_packet_proxy_5s": sum(r["packet_proxy_5s"] for r in genuine_repeats),
            "rel4_repeat_inside_ge2": sum(r["inside_ge2"] for r in rel4_repeats),
            "rel4_repeat_packet_proxy_5s": sum(r["packet_proxy_5s"] for r in rel4_repeats),
            "mean_select_sec": statistics.mean(r["select_sec"] for r in videos),
            "all_exact_k": all(r["actual_k"] == k for r in videos),
            "all_thousands_correct": all(r["unique_k"] == k for r in videos),
        })
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def plot_summary(summary: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ["uniform", "skeleton", "packet_global", "tes_recurrence"]
    labels = ["Uniform", "Skeleton", "Event packets", "TES recurrence"]
    colors = ["#9aa0a6", "#6c8ebf", "#2d9d78", "#d9822b"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), constrained_layout=True)
    metrics = [
        ("inside_ge2", "Instances with ≥2 selected frames", 54),
        ("both_boundaries_2s", "Instances with both boundaries ≤2 s", 54),
        ("packet_proxy_5s", "≥2 inside + both boundaries ≤5 s", 54),
    ]
    for ax, (key, title, total) in zip(axes.flat[:3], metrics):
        width = 0.18
        x = np.arange(len(BUDGETS))
        for i, (method, label, color) in enumerate(zip(methods, labels, colors)):
            vals = [next(r[key] for r in summary if r["method"] == method and r["k"] == k) / total * 100 for k in BUDGETS]
            ax.bar(x + (i - 1.5) * width, vals, width=width, label=label, color=color)
        ax.set_xticks(x, [str(k) for k in BUDGETS])
        ax.set_xlabel("Actual unique-frame budget")
        ax.set_ylabel("Percentage of 54 GT instances")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.18)
    ax = axes.flat[3]
    for method, label, color in zip(methods, labels, colors):
        vals = [next(r["mean_video_max_gap_sec"] for r in summary if r["method"] == method and r["k"] == k) for k in BUDGETS]
        ax.plot(BUDGETS, vals, marker="o", label=label, color=color)
    ax.set_xticks(BUDGETS)
    ax.set_xlabel("Actual unique-frame budget")
    ax.set_ylabel("Mean video max gap (s)")
    ax.set_title("Temporal skeleton gap", fontsize=10)
    ax.grid(alpha=0.18)
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle("CataFrame-TES CPU prototype: pre-inference evidence audit", fontsize=12)
    fig.savefig(out / "coverage_summary.png", dpi=180, facecolor="white")
    fig.savefig(out / "coverage_summary.pdf", facecolor="white")
    plt.close(fig)


def self_test() -> None:
    frames = [
        FrameSignal(
            video_id=1,
            pool_position=i,
            time_sec=float(i),
            source_frame_index=i * 25,
            pixel_mae=(i % 9) / 10,
            brightness_centered_mae=((i + 2) % 7) / 10,
            sharpness=80 + i,
            glare_fraction=0.0,
            top_tile_change_share=(i % 5) / 10,
            dino_adjacent_cosine_distance=((i * 17) % 31) / 100,
            clip_adjacent_cosine_distance=((i * 13) % 23) / 100,
        )
        for i in range(180)
    ]
    for method in (select_uniform, select_skeleton):
        for k in BUDGETS:
            one = method(frames, k)
            two = method(frames, k)
            validate_selection(one)
            assert one.pool_positions == two.pool_positions
    for recurrence in (False, True):
        for k in BUDGETS:
            one = select_event_packets(frames, k, recurrence)
            two = select_event_packets(frames, k, recurrence)
            validate_selection(one)
            assert one.pool_positions == two.pool_positions
    print("SELF_TEST_PASSED", flush=True)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SEL_OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    grouped = load_selector_signals(FEATURE_CSV)
    if sorted(grouped) != [288, 295, 350, 810, 846, 847, 856, 883, 896, 921]:
        raise AssertionError(f"unexpected val videos: {sorted(grouped)}")
    selections: list[Selection] = []
    for video_id, frames in sorted(grouped.items()):
        for k in BUDGETS:
            candidates = [
                select_uniform(frames, k),
                select_skeleton(frames, k),
                select_event_packets(frames, k, recurrence_guard=False),
                select_event_packets(frames, k, recurrence_guard=True),
            ]
            for selection in candidates:
                validate_selection(selection)
                selections.append(selection)
                path = SEL_OUT / f"{selection.method}__k{k}__vid{video_id}.json"
                write_json(path, selection.to_json(frames))
    # Selection manifest is complete before GT is loaded.
    write_json(OUT / "SELECTIONS_FROZEN.json", {
        "selection_files": len(selections),
        "methods": ["uniform", "skeleton", "packet_global", "tes_recurrence"],
        "budgets": list(BUDGETS),
        "videos": sorted(grouped),
        "gt_loaded_before_this_file": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })
    gt = json.loads(GT_JSON.read_text())
    video_rows: list[dict] = []
    for selection in selections:
        doc = selection.to_json(grouped[selection.video_id])
        video_rows.append({
            "method": selection.method,
            "k": selection.k,
            "video_id": selection.video_id,
            "actual_k": doc["stats"]["actual_k"],
            "unique_k": doc["stats"]["unique_k"],
            "pair_count": doc["stats"]["pair_count"],
            "pair_safe_even_k": doc["stats"]["pair_safe_even_k"],
            "all_pairs_native_adjacent": doc["stats"]["all_pairs_native_adjacent"],
            "endpoint_covered": doc["stats"]["endpoint_covered"],
            "max_gap_including_edges_sec": doc["stats"]["max_gap_including_edges_sec"],
            "select_sec": doc["stats"]["select_sec"],
            "event_pair_count": sum(pair.reason.startswith("event_") for pair in selection.pairs),
            "skeleton_pair_count": sum(pair.reason.startswith("skeleton") or pair.reason == "fill_skeleton" for pair in selection.pairs),
        })
    instance_rows = audit_instances(selections, gt, video_rows)
    summary = summarize(instance_rows, video_rows)
    write_csv(OUT / "video_audit.csv", video_rows)
    write_csv(OUT / "instance_audit.csv", instance_rows)
    write_csv(OUT / "summary.csv", summary)
    write_json(OUT / "summary.json", {
        "scope": "CPU-only val10 pre-inference evidence audit; no model predictions",
        "budgets": list(BUDGETS),
        "skeleton_fraction": SKELETON_FRACTION,
        "recurrence_distance_weight": RECURRENCE_DISTANCE_WEIGHT,
        "event_score_weights": EVENT_SCORE_WEIGHTS,
        "boundary_tolerances_sec": list(BOUNDARY_TOLERANCES_SEC),
        "gt_inputs": {"used_for_selection": False, "used_for_posthoc_audit": True},
        "summary": summary,
    })
    provenance = {
        "created_unix": time.time(),
        "runtime_sec": time.time() - started,
        "python": __import__("sys").version,
        "numpy": np.__version__,
        "script_sha256": sha256(Path(__file__)),
        "inputs": {
            "candidate_features": {"path": str(FEATURE_CSV), "sha256": sha256(FEATURE_CSV)},
            "gt_target_instances": {"path": str(GT_JSON), "sha256": sha256(GT_JSON)},
            "val_manifest": {"path": str(VAL_MANIFEST), "sha256": sha256(VAL_MANIFEST)},
        },
        "constraints": [
            "CUDA disabled",
            "No model inference",
            "No network or downloads",
            "No test split",
            "GT excluded from selection",
            "GT used only after SELECTIONS_FROZEN.json was written",
        ],
    }
    write_json(ROOT / "PROVENANCE.json", provenance)
    plot_summary(summary, OUT)
    # Fail closed if any structural selector invariant or obvious GT leak occurred.
    if not all(
        r["actual_k"] == r["k"] and r["unique_k"] == r["k"] and r["pair_safe_even_k"]
        and (r["method"] == "uniform" or r["all_pairs_native_adjacent"])
        for r in video_rows
    ):
        raise AssertionError("selection invariant failed")
    print(json.dumps({"summary": summary, "provenance": provenance}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run()
