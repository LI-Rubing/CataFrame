#!/usr/bin/env python3
"""Post-hoc paired evaluation for the frozen CER pilot; GT is read only here."""
from __future__ import annotations

import collections
import csv
import json
import os
import pathlib
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import dump, legacy_modules

rwv, ev, matcher = legacy_modules()
out = HERE / "evaluations" / f"sparse_e3_{time.time_ns()}"
out.mkdir(parents=True, exist_ok=False)
videos = {
    v["video_id"]: v
    for v in json.loads((HERE / "manifests/val10_manifest.json").read_text())["videos"]
}
gt_all = json.loads((HERE / "audit/gt_all_annotated_intervals.json").read_text())
gt_target = json.loads((HERE / "audit/gt_target_instances.json").read_text())

records = {}
for path in sorted((HERE / "baseline_reused").glob("vid_*/prediction.json")):
    rec = json.loads(path.read_text())
    if rec["method"] == "nested_uniform_0p0625fps":
        rec["method"] = "e2_uniform_0p0625fps"
    records[rec["job_id"]] = (rec, str(path))
for path in sorted((HERE / "results").glob("*/attempt_*/prediction.json")):
    rec = json.loads(path.read_text())
    records[rec["job_id"]] = (rec, str(path))
if len(records) != 30:
    raise SystemExit(f"expected 30 predictions, found {len(records)}")

per_video = []
instances = []
grouped = collections.defaultdict(list)
for job_id, (rec, source) in sorted(records.items()):
    video_id = rec["video_id"]
    v = videos[video_id]
    fps = v["fps"]
    n = v["n_frames"]
    gt = np.zeros(n, dtype=np.int32)
    known = np.zeros(n, dtype=bool)
    for interval in gt_all[str(video_id)]:
        gt[interval["start_frame"]:interval["end_frame"]] = interval["class_id"]
        known[interval["start_frame"]:interval["end_frame"]] = True
    pred = ev["segments_to_frame_labels"](rec["segments"], n, fps)
    pred_runs = ev["compress_runs"](pred)
    gt_runs = ev["compress_runs"](gt)
    cm = np.bincount(gt[known] * 5 + pred[known], minlength=25).reshape(5, 5)
    per_class = matcher["prf"](cm)
    counts = {str(t): ev["segmental_f1"](pred_runs, gt_runs, t)[:3] for t in (.10, .25, .50)}
    targets = [
        (x["class_id"], x["start_frame"], x["end_frame"])
        for x in gt_target[str(video_id)]
    ]
    matches, score_matrix = matcher["match"](pred_runs, targets, .25)
    selected = np.asarray(rec["sampling"]["frame_timestamps_sec"], dtype=float)
    boundary_errors = []
    total_gt_boundaries = 2 * len(targets)
    boundary = {}
    for tol in (2.0, 5.0):
        tp = 0
        errors = []
        pred_boundaries = 2 * len(pred_runs)
        for class_id in range(1, 5):
            for endpoint in (1, 2):
                gt_times = [x[endpoint] / fps for x in targets if x[0] == class_id]
                pred_times = [x[endpoint] / fps for x in pred_runs if x[0] == class_id]
                if not gt_times or not pred_times:
                    continue
                distance = np.abs(np.asarray(gt_times)[:, None] - np.asarray(pred_times)[None, :])
                cost = (distance <= tol) * 10000 + np.maximum(0, 1 - distance / (tol + 1))
                rr, cc = linear_sum_assignment(-cost)
                hits = [(i, j) for i, j in zip(rr, cc) if distance[i, j] <= tol]
                tp += len(hits)
                errors.extend(float(distance[i, j]) for i, j in hits)
        boundary[str(tol)] = {
            "tp": tp,
            "fp": pred_boundaries - tp,
            "fn": total_gt_boundaries - tp,
            "matched_mae_sec": float(np.mean(errors)) if errors else None,
        }
    for target_index, target in enumerate(gt_target[str(video_id)]):
        start, end, class_id = target["start_sec"], target["end_sec"], target["class_id"]
        picked = selected[(selected >= start) & (selected < end)]
        matched_index = matches.get(target_index)
        best = int(score_matrix[target_index].argmax()) if score_matrix.shape[1] and score_matrix[target_index].max() > 0 else None
        matched_pred = pred_runs[matched_index] if matched_index is not None else None
        start_error = matched_pred[1] / fps - start if matched_pred is not None else None
        end_error = matched_pred[2] / fps - end if matched_pred is not None else None
        if matched_pred is not None:
            boundary_errors.extend((abs(start_error), abs(end_error)))
        histogram = np.bincount(pred[target["start_frame"]:target["end_frame"]], minlength=5)
        dominant = int(histogram.argmax())
        flags = []
        if len(picked) == 0:
            flags.append("zero_selected")
        if dominant not in (0, class_id):
            flags.append("dominant_wrong_class")
        if dominant == 0:
            flags.append("dominant_prediction_gap")
        if best is not None and score_matrix[target_index, best] < .25:
            flags.append("same_class_boundary_iou_below_25")
        instances.append({
            "job_id": job_id,
            "method": rec["method"],
            "video_id": video_id,
            **target,
            "selected_unique_frames": len(picked),
            "selected_timestamps": picked.tolist(),
            "match_iou25": matched_index is not None,
            "best_same_class_iou": float(score_matrix[target_index, best]) if best is not None else 0.0,
            "matched_start_sec": matched_pred[1] / fps if matched_pred is not None else None,
            "matched_end_sec": matched_pred[2] / fps if matched_pred is not None else None,
            "start_error_sec": start_error,
            "end_error_sec": end_error,
            "dominant_class": dominant,
            "wrong_class_frame_fraction": float((histogram.sum() - histogram[class_id] - histogram[0]) / histogram.sum()),
            "flags": flags,
        })
    row = {
        "job_id": job_id,
        "method": rec["method"],
        "video_id": video_id,
        "k": rec["actual_k_used"],
        "input_tokens": rec["input_tokens"],
        "accuracy": float(cm.trace() / cm.sum()),
        "macro_f1": float(np.mean([x["f1"] for x in per_class])),
        "per_class": per_class,
        "confusion": cm.tolist(),
        "edit": ev["edit_score"]([x[0] for x in pred_runs], [x[0] for x in gt_runs]) / 100,
        "counts": counts,
        "boundary": boundary,
        "matched_instances": len(matches),
        "gt_instances": len(targets),
        "unmatched_instances": len(targets) - len(matches),
        "matched_boundary_mae_sec": float(np.mean(boundary_errors)) if boundary_errors else None,
        "gen_sec": rec["gen_sec"],
        "peak_gib": rec["peak_allocated_gib"],
        "parse_error": rec["parse_error"],
        "invalid_segments": len(rec["invalid_segments"]),
        "hit_max_new_tokens": rec["hit_max_new_tokens"],
        "source": source,
    }
    for threshold, (tp, fp, fn) in counts.items():
        row[f"F1@{int(float(threshold) * 100)}"] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    per_video.append(row)
    grouped[rec["method"]].append(row)

summary = []
for method, rows in sorted(grouped.items()):
    cm = np.sum([row["confusion"] for row in rows], axis=0)
    per_class = matcher["prf"](cm)
    metric = {
        "method": method,
        "completed": len(rows),
        "expected": 10,
        "missing_video_ids": sorted(set(videos) - {row["video_id"] for row in rows}),
        "video_ids": sorted(row["video_id"] for row in rows),
        "mean_k": float(np.mean([row["k"] for row in rows])),
        "accuracy": float(cm.trace() / cm.sum()),
        "macro_f1": float(np.mean([x["f1"] for x in per_class])),
        "per_class": per_class,
        "confusion": cm.tolist(),
        "edit": float(np.mean([row["edit"] for row in rows])),
        "matched_instances": sum(row["matched_instances"] for row in rows),
        "unmatched_instances": sum(row["unmatched_instances"] for row in rows),
        "gt_instances": sum(row["gt_instances"] for row in rows),
        "parse_errors": sum(bool(row["parse_error"]) for row in rows),
        "invalid_segments": sum(row["invalid_segments"] for row in rows),
        "output_limit_hits": sum(row["hit_max_new_tokens"] for row in rows),
        "mean_input_tokens": float(np.mean([row["input_tokens"] for row in rows])),
        "mean_gen_sec": float(np.mean([row["gen_sec"] for row in rows])),
        "peak_gib": max(row["peak_gib"] for row in rows),
    }
    boundary_mae = [row["matched_boundary_mae_sec"] for row in rows if row["matched_boundary_mae_sec"] is not None]
    metric["mean_matched_boundary_mae_sec"] = float(np.mean(boundary_mae)) if boundary_mae else None
    for threshold in (.10, .25, .50):
        tp, fp, fn = np.sum([row["counts"][str(threshold)] for row in rows], axis=0)
        metric[f"F1@{int(threshold * 100)}"] = float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0
    summary.append(metric)

by_video_method = {(row["video_id"], row["method"]): row for row in per_video}
higher_is_better = ("accuracy", "macro_f1", "edit", "F1@10", "F1@25", "F1@50", "matched_instances")
lower_is_better = ("unmatched_instances", "matched_boundary_mae_sec", "invalid_segments")
pairs = (("sparse_same_stage_visual", "e2_uniform_0p0625fps"), ("sparse_same_stage_control", "e2_uniform_0p0625fps"), ("sparse_same_stage_visual", "sparse_same_stage_control"))
pair_rows = []
for method, reference in pairs:
    for video_id in sorted(videos):
        row = by_video_method[(video_id, method)]
        ref = by_video_method[(video_id, reference)]
        delta = {"comparison": f"{method}_minus_{reference}", "method": method, "reference": reference, "video_id": video_id}
        for key in (*higher_is_better, *lower_is_better):
            a, b = row.get(key), ref.get(key)
            delta[f"{key}_delta"] = float(a - b) if a is not None and b is not None else None
        pair_rows.append(delta)

pair_summary = []
for method, reference in pairs:
    rows = [row for row in pair_rows if row["method"] == method and row["reference"] == reference]
    summary_row = {"comparison": f"{method}_minus_{reference}", "videos": len(rows)}
    for key, direction in [(k, "higher") for k in higher_is_better] + [(k, "lower") for k in lower_is_better]:
        vals = [row[f"{key}_delta"] for row in rows if row[f"{key}_delta"] is not None]
        wins = sum(v > 0 if direction == "higher" else v < 0 for v in vals)
        losses = sum(v < 0 if direction == "higher" else v > 0 for v in vals)
        summary_row[key] = {
            "n": len(vals),
            "mean_delta": float(np.mean(vals)) if vals else None,
            "wins": wins,
            "losses": losses,
            "ties": len(vals) - wins - losses,
            "preferred_direction": direction,
        }
    pair_summary.append(summary_row)

for name, obj in (("metrics.json", summary), ("per_video.json", per_video), ("instances.json", instances), ("pair_deltas.json", pair_rows), ("pair_summary.json", pair_summary)):
    dump(out / name, obj)
for name, rows in (("metrics.csv", summary), ("per_video.csv", per_video), ("instances.csv", instances), ("pair_deltas.csv", pair_rows)):
    with (out / name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
dump(out / "protocol.json", {
    "scope": "Sparse E3 val10; 10 videos x E2 0.0625fps Uniform/visual/control; one complete temporal pair replaced in each intervention arm",
    "primary": "Legacy four-class frame rasterizer, PRF, Edit, greedy segmental F1; known background FP included",
    "instance": "Same-class maximum-cardinality IoU25 one-to-one matching; unmatched count reported alongside boundary errors",
    "boundary": "Endpoint/class-specific one-to-one tolerance 2s and 5s TP/FP/FN; matched absolute boundary MAE",
    "pairing": "Per-video paired deltas against uniform; descriptive wins/losses/ties only, no frame-level significance test",
    "caveats": [
        "val10 is exploratory and the historical test20 exposure prevents treating later test results as blind",
        "Visual and control share the same target pair; visual similarity is a manipulation check, not operation semantics",
        "GT is absent from worker-facing selection/jobs and loaded only in this post-hoc evaluator",
    ],
})
print(f"EVALUATED {out}", flush=True)
for metric in summary:
    print(json.dumps({k: v for k, v in metric.items() if k not in ("per_class", "confusion")}), flush=True)
