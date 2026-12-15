#!/usr/bin/env python3
"""Build the frozen minimal E3 same-instance evidence-replacement experiment.

Stage 1 is a GT-free Uniform selection copied from the prior common 1-fps pool.
Stage 2 reads GT only to locate replaceable whole temporal pairs and writes three
diagnostic arms.  GT is never included in a model job or selection payload.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import random
from collections import defaultdict

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
PRIOR = REPO / "cataframe-prism-ours-20261213-r1"
OUT = HERE / "selections"
AUDIT = HERE / "audit"
JOBS = HERE / "jobs"
VIDEOS = {v["video_id"]: v for v in json.loads((HERE / "manifests/val10_manifest.json").read_text())["videos"]}
GT = json.loads((AUDIT / "gt_target_instances.json").read_text())
METHODS = ("uniform_e3", "same_instance_visual", "same_instance_random")
SCHEMA = "cataframe-e3-same-instance-pairs-r1"
SEED = 20261213


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    out = np.empty(len(values), dtype=np.float64)
    out[order] = np.linspace(0.0, 1.0, len(values)) if len(values) > 1 else 0.0
    return out


def normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def in_instance(pos: int, times: np.ndarray, target: dict) -> bool:
    t = float(times[pos])
    return target["start_sec"] <= t < target["end_sec"]


def pair_combos(p1: int, p2: int, n: int, base_set: set[int]) -> list[tuple[int, int]]:
    cand1 = [p for p in (p1 - 1, p1 + 1) if 0 <= p < n]
    cand2 = [p for p in (p2 - 1, p2 + 1) if 0 <= p < n]
    combos = []
    for a in cand1:
        for b in cand2:
            if a != b and a < b and a not in base_set and b not in base_set:
                combos.append((a, b))
    return sorted(set(combos))


def visual_pair_similarity(dino: np.ndarray, clip: np.ndarray, src: tuple[int, int], dst: tuple[int, int]) -> float:
    d = 0.65 * float(np.dot(dino[src[0]], dino[dst[0]]) + np.dot(dino[src[1]], dino[dst[1]])) / 2.0
    c = 0.35 * float(np.dot(clip[src[0]], clip[dst[0]]) + np.dot(clip[src[1]], clip[dst[1]])) / 2.0
    return d + c


def pair_quality(quality: np.ndarray, combo: tuple[int, int]) -> float:
    return float((quality[combo[0]] + quality[combo[1]]) / 2.0)


def spread_order(pairs: list[dict], target: dict) -> list[dict]:
    midpoint = (float(target["start_sec"]) + float(target["end_sec"])) / 2.0
    return sorted(pairs, key=lambda x: (abs(x["source_mid_sec"] - midpoint), x["pair_rank"]))


# Load metadata/features/quality without opening GT.
quality_rows: dict[int, dict[int, dict]] = defaultdict(dict)
with (AUDIT / "candidate_pixel_feature_statistics.csv").open(newline="") as f:
    for row in csv.DictReader(f):
        quality_rows[int(row["video_id"])][int(row["pool_position"])] = row

records = []
selection_docs = {}
for p in sorted((PRIOR / "selections").glob("uniform_pool__*.json")):
    base_doc = json.loads(p.read_text())
    vid = int(base_doc["video_id"])
    k = int(base_doc["k"])
    meta = json.loads((PRIOR / f"pool_meta/vid_{vid}/meta.json").read_text())
    n = len(meta["frame_indices"])
    times = np.asarray(meta["frame_timestamps_sec"], dtype=np.float64)
    dino = normalize_rows(np.load(PRIOR / f"feature_cache/vid_{vid}/dinov2.npy"))
    clip = normalize_rows(np.load(PRIOR / f"feature_cache/vid_{vid}/clip_l14_336.npy"))
    sharp = np.asarray([float(quality_rows[vid][i]["sharpness"] or 0.0) for i in range(n)])
    glare = np.asarray([float(quality_rows[vid][i]["glare_fraction"] or 0.0) for i in range(n)])
    quality = rank01(sharp) - rank01(glare)
    base = [int(x) for x in base_doc["selected_pool_positions"]]
    if len(base) != k or len(set(base)) != k or base != sorted(base) or k % 2:
        raise RuntimeError(f"invalid base selection vid={vid}")
    base_set = set(base)
    q_pairs = 2  # four frames per video: the minimal even intervention for Qwen pairs

    eligible = []
    for pair_rank in range(k // 2):
        src = (base[2 * pair_rank], base[2 * pair_rank + 1])
        hits = [g for g in GT[str(vid)] if in_instance(src[0], times, g) and in_instance(src[1], times, g)]
        if len(hits) != 1:
            continue
        target = hits[0]
        combos = [c for c in pair_combos(src[0], src[1], n, base_set) if in_instance(c[0], times, target) and in_instance(c[1], times, target)]
        if not combos:
            continue
        scored = []
        for combo in combos:
            scored.append({
                "positions": combo,
                "times_sec": [float(times[combo[0]]), float(times[combo[1]])],
                "visual_similarity": visual_pair_similarity(dino, clip, src, combo),
                "quality": pair_quality(quality, combo),
                "mean_abs_time_offset_sec": float(np.mean([abs(times[combo[0]] - times[src[0]]), abs(times[combo[1]] - times[src[1]])])),
                "pair_span_error_sec": abs(float(times[combo[1]] - times[combo[0]]) - float(times[src[1]] - times[src[0]])),
            })
        eligible.append({
            "pair_rank": pair_rank,
            "source_pair": src,
            "source_times_sec": [float(times[src[0]]), float(times[src[1]])],
            "source_mid_sec": float((times[src[0]] + times[src[1]]) / 2.0),
            "target_instance": int(target["target_instance"]),
            "class_id": int(target["class_id"]),
            "target_start_sec": float(target["start_sec"]),
            "target_end_sec": float(target["end_sec"]),
            "combos": scored,
        })

    by_instance = defaultdict(list)
    for row in eligible:
        by_instance[row["target_instance"]].append(row)
    for g in GT[str(vid)]:
        inst = int(g["target_instance"])
        if inst in by_instance:
            by_instance[inst] = spread_order(by_instance[inst], g)
    inst_order = sorted(by_instance, key=lambda x: (next(g["class_id"] for g in GT[str(vid)] if g["target_instance"] == x), x))

    rng = random.Random(SEED + vid * 1009)
    used_replacement_positions: set[int] = set()
    replacements = []
    attempts = []
    instance_counts = defaultdict(int)
    attempted_ranks: set[int] = set()

    def feasible_options(t: dict) -> tuple[list[tuple[dict, list[dict]]], str | None]:
        feasible = []
        all_overlap = True
        for a in t["combos"]:
            if set(a["positions"]) & used_replacement_positions or set(a["positions"]) & base_set:
                continue
            all_overlap = False
            b_pool = []
            seen_b = set()
            for b in t["combos"]:
                bp = b["positions"]
                if bp == a["positions"] or bp in seen_b:
                    continue
                if set(bp) & used_replacement_positions or set(bp) & set(a["positions"]):
                    continue
                if abs(b["mean_abs_time_offset_sec"] - a["mean_abs_time_offset_sec"]) > 0.51:
                    continue
                if b["pair_span_error_sec"] > a["pair_span_error_sec"] + 1.01:
                    continue
                if abs(b["quality"] - a["quality"]) > 0.15:
                    continue
                b_pool.append(b)
                seen_b.add(bp)
            if b_pool:
                feasible.append((a, b_pool))
        if feasible:
            return feasible, None
        if all_overlap:
            return [], "all_one_second_replacements_overlap_prior_or_base_frames"
        return [], "no_second_candidate_pair_within_time_span_quality_tolerance"

    while len(replacements) < q_pairs:
        progressed = False
        min_count = min((instance_counts[i] for i in by_instance), default=0)
        for inst in inst_order:
            if len(replacements) >= q_pairs:
                break
            if instance_counts[inst] != min_count:
                continue
            for t in by_instance[inst]:
                if t["pair_rank"] in attempted_ranks:
                    continue
                attempted_ranks.add(t["pair_rank"])
                feasible, why = feasible_options(t)
                if not feasible:
                    attempts.append({"pair_rank": t["pair_rank"], "target_instance": inst, "status": "rejected", "reason": why})
                    continue
                a, b_pool = max(feasible, key=lambda x: (x[0]["visual_similarity"], -x[0]["quality"]))
                b = rng.choice(b_pool)
                used_replacement_positions.update(a["positions"])
                used_replacement_positions.update(b["positions"])
                instance_counts[inst] += 1
                replacements.append({
                    **t,
                    "visual_replacement": a,
                    "random_replacement": b,
                    "time_match_abs_sec": abs(a["mean_abs_time_offset_sec"] - b["mean_abs_time_offset_sec"]),
                    "span_match_abs_sec": abs(a["pair_span_error_sec"] - b["pair_span_error_sec"]),
                    "quality_match_abs": abs(a["quality"] - b["quality"]),
                })
                attempts.append({"pair_rank": t["pair_rank"], "target_instance": inst, "status": "selected", "reason": None})
                progressed = True
                break
        if not progressed:
            break
    if not replacements:
        raise RuntimeError(f"no E3 target pairs vid={vid}")

    visual = base.copy()
    random_arm = base.copy()
    for r in replacements:
        pr = r["pair_rank"]
        visual[2 * pr:2 * pr + 2] = list(r["visual_replacement"]["positions"])
        random_arm[2 * pr:2 * pr + 2] = list(r["random_replacement"]["positions"])
    visual = sorted(visual)
    random_arm = sorted(random_arm)
    for name, arm in (("same_instance_visual", visual), ("same_instance_random", random_arm)):
        if len(arm) != k or len(set(arm)) != k:
            raise RuntimeError(f"invalid {name} vid={vid}")
        touched = set(arm) - base_set
        expected = set()
        for r in replacements:
            expected.update(r[name.split("_")[-1] + "_replacement"]["positions"])
        if touched != expected:
            raise RuntimeError(f"unexpected touched frames vid={vid} {name}")
    rec = {
        "video_id": vid,
        "k": k,
        "q_pairs": q_pairs,
        "eligible_pairs": len(eligible),
        "target_pairs": len(replacements),
        "replacements": replacements,
        "base_positions": base,
        "visual_positions": visual,
        "random_positions": random_arm,
        "attempts": attempts,
        "unmatched_reason": None if len(replacements) == q_pairs else "not_enough_nonoverlapping_same-instance_pairs_with_matched_control_after_exhausting_eligible_pairs",
    }
    records.append(rec)

    common = {
        "schema_version": SCHEMA,
        "video_id": vid,
        "k": k,
        "candidate_count": n,
        "candidate_pool": "frozen common 1-fps val10 pool",
        "model_input_gt": False,
    }
    selection_docs[(vid, "uniform_e3")] = {
        **common,
        "method": "uniform_e3",
        "method_display_name": "Uniform temporal-pair skeleton",
        "gt_conditioned": False,
        "offline_intervention_gt_used": False,
        "selected_pool_positions": base,
        "selected_source_frame_indices": [int(meta["frame_indices"][i]) for i in base],
        "timestamps_sec": [float(times[i]) for i in base],
    }
    for method, positions in (("same_instance_visual", visual), ("same_instance_random", random_arm)):
        selection_docs[(vid, method)] = {
            **common,
            "method": method,
            "method_display_name": "same-GT-stage visual-neighbor temporal pairs (semantic validity unverified)" if method.endswith("visual") else "same-GT-stage random temporal pairs matched on time and quality",
            "gt_conditioned": True,
            "offline_intervention_gt_used": True,
            "selected_pool_positions": positions,
            "selected_source_frame_indices": [int(meta["frame_indices"][i]) for i in positions],
            "timestamps_sec": [float(times[i]) for i in positions],
            "replacement_pair_ranks": [int(r["pair_rank"]) for r in replacements],
        }

for (vid, method), doc in sorted(selection_docs.items()):
    path = OUT / f"e3__{method}__k{doc['k']}__vid{vid}.json"
    if path.exists():
        raise RuntimeError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    if method != "uniform_e3":
        job_id = f"E3__{method}__k{doc['k']}__vid{vid}"
        (JOBS / f"{job_id}.json").write_text(json.dumps({
            "phase": "E3_SAME_INSTANCE",
            "job_id": job_id,
            "video_id": vid,
            "method": method,
            "selection_path": str(path.relative_to(HERE)),
        }, indent=2) + "\n")

(AUDIT / "BASE_BUILD_RECORD.json").write_text(json.dumps({
    "status": "built",
    "schema": SCHEMA,
    "videos": len(records),
    "selection_files": len(selection_docs),
    "model_jobs": len(selection_docs) - len(records),
    "reused_baseline_jobs": len(records),
    "methods": list(METHODS),
    "target_fraction_rule": "replace two complete Qwen temporal pairs (four frames) per video; 1.85%-6.45% of frames depending on K",
    "max_frame_shift_per_member": 1,
    "pairing_control": "same source pair rank; visual arm chooses highest frozen DINO/CLIP pair similarity; random arm uniformly samples from alternatives with time offset within 0.51s and normalized quality difference <=0.15",
    "gt_boundary": "base selection GT-free; GT read only after base copy to locate same-instance pair and audit; GT fields are stored only in this audit record and excluded from model-facing selection files and jobs",
    "baseline_reuse": "Uniform selection is identical to the prior common-pool run; reuse only after CPU equality gate confirms indices, prompt, model, processor and decoding provenance",
    "semantic_validity": "unverified; visual similarity does not establish same operation",
    "records": records,
}, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({
    "videos": len(records),
    "selection_files": len(selection_docs),
    "model_jobs": len(selection_docs) - len(records),
    "reused_baseline_jobs": len(records),
    "target_pairs": sum(r["target_pairs"] for r in records),
    "requested_pairs": sum(r["q_pairs"] for r in records),
    "by_video": {r["video_id"]: {"k": r["k"], "q": r["q_pairs"], "done": r["target_pairs"], "eligible": r["eligible_pairs"]} for r in records},
}, indent=2))
