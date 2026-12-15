#!/usr/bin/env python3
"""Coverage-constrained temporal evidence replacement (CataFrame-CER).

Selection sees only frozen, GT-free frame features. GT is loaded after all
selections have been written and is used only for post-hoc audit.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("MPLCONFIGDIR", "@@CATAFRAME_RUNS_ROOT@@/cataframe-cer-mpl")

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
FEATURE_CSV = REPO / "cataframe-rel4-launch-20261212/val10_evidence_analysis_r1/artifacts/candidate_pixel_feature_statistics.csv"
GT_JSON = REPO / "cataframe-chapter3-evidence-20261212-r1/audit/gt_target_instances.json"
VAL_MANIFEST = REPO / "cataframe-chapter3-evidence-20261212-r1/manifests/val10_manifest.json"
AUDIT = ROOT / "audit"
SEL = ROOT / "selections"
BUDGETS = (64, 128)
Q_LIMITS = (0.0, 0.125, 0.25, 0.375, 0.5)
EVENT_SCORE_WEIGHTS = {
    "dino_change": 0.45,
    "clip_change": 0.20,
    "pixel_change": 0.15,
    "tile_change": 0.10,
    "quality": 0.10,
    "glare_penalty": 0.15,
}


@dataclass(frozen=True)
class Frame:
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
class Selection:
    method: str
    q_limit: float
    k: int
    frames: list[Frame]
    scores: np.ndarray
    positions: list[int]
    baseline_positions: list[int]
    baseline_max_gap: float
    max_gap: float
    select_sec: float

    @property
    def video_id(self) -> int:
        return self.frames[0].video_id

    @property
    def times(self) -> list[float]:
        return [self.frames[i].time_sec for i in self.positions]

    def to_json(self) -> dict:
        base = set(self.baseline_positions)
        changed = [i not in base for i in self.positions]
        pairs = []
        for pair_id, rank in enumerate(range(0, self.k, 2)):
            members = [rank, rank + 1]
            pos = [self.positions[i] for i in members]
            ts = [self.frames[i].time_sec for i in pos]
            src = [self.frames[i].source_frame_index for i in pos]
            pairs.append({
                "pair_id": pair_id,
                "selection_ranks": members,
                "pool_positions": pos,
                "source_frame_indices": src,
                "timestamps_sec": ts,
                "chronological_pair": True,
                "pair_span_sec": ts[1] - ts[0],
                "pair_mean_event_score": float(np.mean([self.scores[i] for i in pos])),
                "contains_replacement": bool(changed[rank] or changed[rank + 1]),
            })
        return {
            "schema_version": "cataframe-cer-cpu-r1",
            "method": self.method,
            "k": self.k,
            "q_limit": self.q_limit,
            "video_id": self.video_id,
            "selection_input": {
                "candidate_pool": "frozen val10 1 fps feature pool",
                "gt_conditioned": False,
                "oracle_diagnostic": False,
                "features": list(EVENT_SCORE_WEIGHTS),
            },
            "selected_pool_positions": self.positions,
            "selected_source_frame_indices": [self.frames[i].source_frame_index for i in self.positions],
            "timestamps_sec": self.times,
            "temporal_pairs": pairs,
            "stats": {
                "actual_k": len(self.positions),
                "unique_k": len(set(self.positions)),
                "replaced_slots": sum(changed),
                "replacement_fraction": sum(changed) / self.k,
                "baseline_max_gap_sec": self.baseline_max_gap,
                "max_gap_including_edges_sec": self.max_gap,
                "max_gap_ratio_vs_uniform": self.max_gap / self.baseline_max_gap,
                "coverage_guarantee_holds": self.max_gap <= self.baseline_max_gap + 1e-9,
                "selected_mean_event_score": float(np.mean([self.scores[i] for i in self.positions])),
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


def load_frames(path: Path) -> dict[int, list[Frame]]:
    grouped: dict[int, list[Frame]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            frame = Frame(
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
            grouped.setdefault(frame.video_id, []).append(frame)
    for vid, frames in grouped.items():
        frames.sort(key=lambda x: x.pool_position)
        if [x.pool_position for x in frames] != list(range(len(frames))):
            raise AssertionError(f"video {vid}: non-contiguous candidate pool")
    return grouped


def robust_standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    med = float(np.median(values))
    q25, q75 = np.quantile(values, [0.25, 0.75])
    return np.clip((values - med) / max(float(q75 - q25), 1e-8), -4.0, 4.0)


def event_scores(frames: list[Frame]) -> np.ndarray:
    dino = robust_standardize(np.asarray([x.dino_adjacent_cosine_distance for x in frames]))
    clip = robust_standardize(np.asarray([x.clip_adjacent_cosine_distance for x in frames]))
    pixel = robust_standardize(np.asarray([x.pixel_mae for x in frames]))
    bright = robust_standardize(np.asarray([x.brightness_centered_mae for x in frames]))
    tile = robust_standardize(np.asarray([x.top_tile_change_share for x in frames]))
    sharp = robust_standardize(np.log1p(np.asarray([x.sharpness for x in frames])))
    glare = robust_standardize(np.asarray([x.glare_fraction for x in frames]))
    raw = (
        EVENT_SCORE_WEIGHTS["dino_change"] * dino
        + EVENT_SCORE_WEIGHTS["clip_change"] * clip
        + EVENT_SCORE_WEIGHTS["pixel_change"] * (0.5 * pixel + 0.5 * bright)
        + EVENT_SCORE_WEIGHTS["tile_change"] * tile
        + EVENT_SCORE_WEIGHTS["quality"] * sharp
        - EVENT_SCORE_WEIGHTS["glare_penalty"] * np.maximum(glare, 0.0)
    )
    score = np.convolve(raw, np.asarray([0.2, 0.6, 0.2]), mode="same")
    # Endpoints are selected by the coverage skeleton and cannot move, but
    # their finite scores must still count in the post-hoc evidence summary.
    score[0] = raw[0]
    score[-1] = raw[-1]
    return score


def uniform_positions(frames: list[Frame], k: int) -> list[int]:
    if k % 2 or not 0 < k <= len(frames):
        raise ValueError("K must be even and no larger than the candidate pool")
    pos = np.linspace(0, len(frames) - 1, k, dtype=int).tolist()
    if len(set(pos)) != k:
        raise AssertionError("uniform selector produced duplicate positions")
    return pos


def temporal_max_gap(frames: list[Frame], positions: list[int]) -> float:
    ts = [frames[i].time_sec for i in sorted(positions)]
    duration = frames[-1].time_sec
    return max([ts[0], duration - ts[-1], *[b - a for a, b in zip(ts, ts[1:])]])


def method_name(q_limit: float) -> str:
    return "uniform" if q_limit == 0 else f"cer_q{int(round(q_limit * 1000)):03d}"


def select_cer(frames: list[Frame], scores: np.ndarray, k: int, q_limit: float) -> Selection:
    started = time.perf_counter()
    baseline = uniform_positions(frames, k)
    times = np.asarray([x.time_sec for x in frames], dtype=np.float64)
    baseline_gap = temporal_max_gap(frames, baseline)
    positions = baseline.copy()
    allowed_moves = int(round(q_limit * k))
    moved_slots: set[int] = set()

    while len(moved_slots) < allowed_moves:
        best_gain = 1e-10
        best_move: tuple[int, int] | None = None
        for i in range(1, k - 1):
            if i in moved_slots:
                continue
            lo = times[positions[i + 1]] - baseline_gap
            hi = times[positions[i - 1]] + baseline_gap
            left = int(np.searchsorted(times, lo - 1e-12, side="left"))
            right = int(np.searchsorted(times, hi + 1e-12, side="right"))
            if right <= left:
                continue
            occupied = set(positions)
            for candidate in range(max(1, left), min(len(frames) - 1, right)):
                if candidate in occupied or not math.isfinite(float(scores[candidate])):
                    continue
                gain = float(scores[candidate] - scores[positions[i]])
                if gain > best_gain:
                    best_gain = gain
                    best_move = (i, candidate)
        if best_move is None:
            break
        i, candidate = best_move
        positions[i] = candidate
        moved_slots.add(i)

    positions = sorted(positions)
    max_gap = temporal_max_gap(frames, positions)
    if max_gap > baseline_gap + 1e-9:
        raise AssertionError("coverage constraint violated")
    if len(positions) != k or len(set(positions)) != k:
        raise AssertionError("K or uniqueness invariant violated")
    if positions[0] != 0 or positions[-1] != len(frames) - 1:
        raise AssertionError("endpoint invariant violated")
    return Selection(
        method=method_name(q_limit),
        q_limit=q_limit,
        k=k,
        frames=frames,
        scores=scores,
        positions=positions,
        baseline_positions=baseline,
        baseline_max_gap=baseline_gap,
        max_gap=max_gap,
        select_sec=time.perf_counter() - started,
    )


def select_random_control(frames: list[Frame], scores: np.ndarray, k: int, q_limit: float) -> Selection:
    """Coverage-matched control: random locally admissible slots, no score ranking."""
    started = time.perf_counter()
    baseline = uniform_positions(frames, k)
    times = np.asarray([x.time_sec for x in frames], dtype=np.float64)
    baseline_gap = temporal_max_gap(frames, baseline)
    positions = baseline.copy()
    allowed_moves = int(round(q_limit * k))
    seed = int.from_bytes(hashlib.sha256(f"cer-random|{frames[0].video_id}|{k}|{q_limit:.6f}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    slot_order = rng.permutation(np.arange(1, k - 1)).tolist()
    moved = 0
    for i in slot_order:
        if moved >= allowed_moves:
            break
        lo = times[positions[i + 1]] - baseline_gap
        hi = times[positions[i - 1]] + baseline_gap
        left = int(np.searchsorted(times, lo - 1e-12, side="left"))
        right = int(np.searchsorted(times, hi + 1e-12, side="right"))
        occupied = set(positions)
        candidates = [x for x in range(max(1, left), min(len(frames) - 1, right)) if x not in occupied]
        if not candidates:
            continue
        positions[i] = int(candidates[int(rng.integers(len(candidates)))])
        moved += 1
    positions = sorted(positions)
    max_gap = temporal_max_gap(frames, positions)
    if max_gap > baseline_gap + 1e-9:
        raise AssertionError("random control violated coverage constraint")
    return Selection(
        method="random_q375",
        q_limit=q_limit,
        k=k,
        frames=frames,
        scores=scores,
        positions=positions,
        baseline_positions=baseline,
        baseline_max_gap=baseline_gap,
        max_gap=max_gap,
        select_sec=time.perf_counter() - started,
    )


def nearest(values: np.ndarray, target: float) -> float:
    return float(np.min(np.abs(values - target))) if len(values) else float("nan")


def audit_instances(selections: list[Selection], gt: dict[str, list[dict]], video_rows: dict[tuple[str, int, int], dict]) -> list[dict]:
    rows: list[dict] = []
    for sel in selections:
        values = np.asarray(sel.times)
        scores = np.asarray([sel.scores[i] for i in sel.positions])
        pair_times = [values[0::2], values[1::2]]
        for inst in gt[str(sel.video_id)]:
            start, end = float(inst["start_sec"]), float(inst["end_sec"])
            inside = values[(values >= start) & (values < end)]
            pair_inside = [
                bool(start <= values[2 * p] < end and start <= values[2 * p + 1] < end)
                for p in range(sel.k // 2)
            ]
            row = {
                "method": sel.method,
                "q_limit": sel.q_limit,
                "k": sel.k,
                "video_id": sel.video_id,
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
                "selected_pair_inside_n": sum(pair_inside),
                "selected_pair_inside_ge1": sum(pair_inside) >= 1,
                "nearest_start_sec": nearest(values, start),
                "nearest_end_sec": nearest(values, end),
                "start_within_2s": bool(np.any(np.abs(values - start) <= 2.0)),
                "end_within_2s": bool(np.any(np.abs(values - end) <= 2.0)),
                "start_within_5s": bool(np.any(np.abs(values - start) <= 5.0)),
                "end_within_5s": bool(np.any(np.abs(values - end) <= 5.0)),
                "selected_inside_mean_event_score": float(np.mean(scores[(values >= start) & (values < end)])) if len(inside) else float("nan"),
                "video_max_gap_sec": video_rows[(sel.method, sel.k, sel.video_id)]["max_gap_including_edges_sec"],
            }
            row["both_boundaries_2s"] = row["start_within_2s"] and row["end_within_2s"]
            row["both_boundaries_5s"] = row["start_within_5s"] and row["end_within_5s"]
            row["packet_proxy_5s"] = row["inside_ge2"] and row["both_boundaries_5s"]
            rows.append(row)
    return rows


def summarize(instances: list[dict], videos: list[dict]) -> list[dict]:
    out = []
    for method, k in sorted({(r["method"], r["k"]) for r in instances}):
        rows = [r for r in instances if r["method"] == method and r["k"] == k]
        genuine_repeats = [r for r in rows if r["repeated_original_phase"]]
        rel4_repeats = [r for r in rows if r["repeated_rel4"]]
        vids = [r for r in videos if r["method"] == method and r["k"] == k]
        uniform_scores = {
            row["video_id"]: row["selected_mean_event_score"]
            for row in videos if row["method"] == "uniform" and row["k"] == k
        }
        out.append({
            "method": method,
            "q_limit": rows[0]["q_limit"],
            "k": k,
            "instances": len(rows),
            "zero_selected": sum(r["zero_selected"] for r in rows),
            "inside_ge2": sum(r["inside_ge2"] for r in rows),
            "inside_ge4": sum(r["inside_ge4"] for r in rows),
            "pair_inside_ge1": sum(r["selected_pair_inside_ge1"] for r in rows),
            "both_boundaries_2s": sum(r["both_boundaries_2s"] for r in rows),
            "both_boundaries_5s": sum(r["both_boundaries_5s"] for r in rows),
            "packet_proxy_5s": sum(r["packet_proxy_5s"] for r in rows),
            "mean_nearest_start_sec": statistics.mean(r["nearest_start_sec"] for r in rows),
            "mean_nearest_end_sec": statistics.mean(r["nearest_end_sec"] for r in rows),
            "genuine_repeat_instances": len(genuine_repeats),
            "genuine_repeat_zero_selected": sum(r["zero_selected"] for r in genuine_repeats),
            "genuine_repeat_inside_ge2": sum(r["inside_ge2"] for r in genuine_repeats),
            "genuine_repeat_pair_inside_ge1": sum(r["selected_pair_inside_ge1"] for r in genuine_repeats),
            "genuine_repeat_both_boundaries_5s": sum(r["both_boundaries_5s"] for r in genuine_repeats),
            "rel4_repeat_instances": len(rel4_repeats),
            "rel4_repeat_inside_ge2": sum(r["inside_ge2"] for r in rel4_repeats),
            "rel4_repeat_pair_inside_ge1": sum(r["selected_pair_inside_ge1"] for r in rel4_repeats),
            "mean_video_max_gap_sec": statistics.mean(r["max_gap_including_edges_sec"] for r in vids),
            "max_video_max_gap_sec": max(r["max_gap_including_edges_sec"] for r in vids),
            "mean_replacement_fraction": statistics.mean(r["replacement_fraction"] for r in vids),
            "coverage_guarantee_all": all(r["coverage_guarantee_holds"] for r in vids),
            "mean_selected_event_score": statistics.mean(r["selected_mean_event_score"] for r in vids),
            "mean_selected_event_score_delta_vs_uniform": statistics.mean(
                r["selected_mean_event_score"] - uniform_scores[r["video_id"]] for r in vids
            ),
            "all_exact_k": all(r["actual_k"] == k for r in vids),
            "all_unique_k": all(r["unique_k"] == k for r in vids),
            "mean_select_sec": statistics.mean(r["select_sec"] for r in vids),
        })
    return out


def gt_posthoc_diagnostics(grouped: dict[int, list[Frame]], gt: dict[str, list[dict]]) -> dict:
    inside, outside, boundary2, boundary5 = [], [], [], []
    for vid, frames in grouped.items():
        times = np.asarray([x.time_sec for x in frames])
        scores = event_scores(frames)
        in_mask = np.zeros(len(frames), dtype=bool)
        b2 = np.zeros(len(frames), dtype=bool)
        b5 = np.zeros(len(frames), dtype=bool)
        for inst in gt[str(vid)]:
            start, end = float(inst["start_sec"]), float(inst["end_sec"])
            in_mask |= (times >= start) & (times < end)
            b2 |= np.abs(times - start) <= 2.0
            b2 |= np.abs(times - end) <= 2.0
            b5 |= np.abs(times - start) <= 5.0
            b5 |= np.abs(times - end) <= 5.0
        inside.extend(scores[in_mask])
        outside.extend(scores[~in_mask])
        boundary2.extend(scores[b2])
        boundary5.extend(scores[b5])
    all_scores = np.asarray(inside + outside)
    threshold = float(np.quantile(all_scores, 0.90))
    def describe(values: list[float]) -> dict:
        arr = np.asarray(values)
        return {
            "n": len(arr),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "top_decile_fraction": float(np.mean(arr >= threshold)),
            "score_gt_1_fraction": float(np.mean(arr > 1.0)),
        }
    return {
        "scope": "post-hoc GT diagnostic only; not used by any selector",
        "global_top_decile_threshold": threshold,
        "inside_target_instances": describe(inside),
        "outside_target_instances": describe(outside),
        "within_2s_of_boundary": describe(boundary2),
        "within_5s_of_boundary": describe(boundary5),
        "interpretation": "The change score is weakly enriched inside target instances and near boundaries. This descriptive signal supports feasibility testing, not an accuracy claim or a selector trained on GT.",
    }


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=True))
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def plot(summary: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = [r for r in summary if r["method"] != "uniform"]
    colors = ["#b8c0c8", "#78a6c8", "#427b91", "#b66043"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    for ax, key, title, ylim in [
        (axes[0, 0], "zero_selected", "Zero-covered GT instances (lower is better)", (0, 2)),
        (axes[0, 1], "both_boundaries_2s", "Both boundaries within 2 s (of 54)", (0, 45)),
        (axes[1, 0], "mean_selected_event_score", "Mean selected event score", None),
    ]:
        for k in BUDGETS:
            rows = [r for r in methods if r["k"] == k]
            ax.plot([r["q_limit"] for r in rows], [r[key] for r in rows], marker="o", label=f"K={k}")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Replacement budget q")
        ax.grid(alpha=0.2)
        if ylim:
            ax.set_ylim(*ylim)
    ax = axes[1, 1]
    for k in BUDGETS:
        rows = [r for r in summary if r["k"] == k]
        ax.plot([r["q_limit"] for r in rows], [r["mean_video_max_gap_sec"] for r in rows], marker="o", label=f"K={k}")
    ax.set_title("Mean maximum temporal gap", fontsize=10)
    ax.set_xlabel("Replacement budget q")
    ax.set_ylabel("seconds")
    ax.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("CataFrame-CER: coverage-constrained CPU audit", fontsize=12)
    fig.savefig(output / "cer_audit.png", dpi=180, facecolor="white")
    fig.savefig(output / "cer_audit.pdf", facecolor="white")
    plt.close(fig)


def run() -> None:
    started = time.time()
    AUDIT.mkdir(parents=True, exist_ok=True)
    SEL.mkdir(parents=True, exist_ok=True)
    grouped = load_frames(FEATURE_CSV)
    expected = [288, 295, 350, 810, 846, 847, 856, 883, 896, 921]
    if sorted(grouped) != expected:
        raise AssertionError(f"unexpected videos: {sorted(grouped)}")
    selections = []
    for vid, frames in sorted(grouped.items()):
        scores = event_scores(frames)
        for k in BUDGETS:
            for q_limit in Q_LIMITS:
                selection = select_cer(frames, scores, k, q_limit)
                selections.append(selection)
                write_json(SEL / f"{selection.method}__k{k}__vid{vid}.json", selection.to_json())
            random_control = select_random_control(frames, scores, k, 0.375)
            selections.append(random_control)
            write_json(SEL / f"{random_control.method}__k{k}__vid{vid}.json", random_control.to_json())
    write_json(AUDIT / "SELECTIONS_FROZEN.json", {
        "selection_files": len(selections),
        "methods": [method_name(q) for q in Q_LIMITS] + ["random_q375"],
        "budgets": list(BUDGETS),
        "videos": expected,
        "gt_loaded_before_this_file": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })

    video_rows = []
    video_index = {}
    for sel in selections:
        row = {
            "method": sel.method,
            "q_limit": sel.q_limit,
            "k": sel.k,
            "video_id": sel.video_id,
            "actual_k": len(sel.positions),
            "unique_k": len(set(sel.positions)),
            "replaced_slots": sum(i not in set(sel.baseline_positions) for i in sel.positions),
            "replacement_fraction": sum(i not in set(sel.baseline_positions) for i in sel.positions) / sel.k,
            "baseline_max_gap_sec": sel.baseline_max_gap,
            "max_gap_including_edges_sec": sel.max_gap,
            "coverage_guarantee_holds": sel.max_gap <= sel.baseline_max_gap + 1e-9,
            "selected_mean_event_score": float(np.mean([sel.scores[i] for i in sel.positions])),
            "select_sec": sel.select_sec,
        }
        video_rows.append(row)
        video_index[(sel.method, sel.k, sel.video_id)] = row

    gt = json.loads(GT_JSON.read_text())
    instance_rows = audit_instances(selections, gt, video_index)
    summary = summarize(instance_rows, video_rows)
    diagnostic = gt_posthoc_diagnostics(grouped, gt)
    write_csv(AUDIT / "video_audit.csv", video_rows)
    write_csv(AUDIT / "instance_audit.csv", instance_rows)
    write_csv(AUDIT / "summary.csv", summary)
    write_json(AUDIT / "summary.json", {
        "scope": "CPU-only val10 pre-inference coverage and evidence audit; no predictions",
        "budgets": list(BUDGETS),
        "q_limits": list(Q_LIMITS),
        "event_score_weights": EVENT_SCORE_WEIGHTS,
        "coverage_constraint": "maximum gap including both video edges must be no larger than the same-K uniform baseline",
        "temporal_pair_definition": "successive pairs in the final chronological model-input sequence; native frame adjacency is not required",
        "summary": summary,
    })
    write_json(AUDIT / "gt_posthoc_diagnostic.json", diagnostic)
    provenance = {
        "created_unix": time.time(),
        "runtime_sec": time.time() - started,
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
            "GT loaded only after selections were frozen",
        ],
    }
    write_json(ROOT / "PROVENANCE.json", provenance)
    plot(summary, AUDIT)
    if not all(r["coverage_guarantee_holds"] and r["actual_k"] == r["k"] and r["unique_k"] == r["k"] for r in video_rows):
        raise AssertionError("selector invariant failed")
    print(json.dumps({"summary": summary, "diagnostic": diagnostic, "provenance": provenance}, indent=2), flush=True)


if __name__ == "__main__":
    run()
