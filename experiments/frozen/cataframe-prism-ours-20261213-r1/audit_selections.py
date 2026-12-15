#!/usr/bin/env python3
"""CPU audit after selection freeze; GT is read only in this script."""
from __future__ import annotations

import csv
import json
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
frozen = json.loads((HERE / "audit/SELECTIONS_FROZEN.json").read_text())
if frozen.get("status") != "frozen":
    raise SystemExit("selections must be frozen first")
videos = {v["video_id"]: v for v in json.loads((HERE / "manifests/val10_manifest.json").read_text())["videos"]}
gt_all = json.loads((HERE / "audit/gt_all_annotated_intervals.json").read_text())
gt_target = json.loads((HERE / "audit/gt_target_instances.json").read_text())

instances = []
videos_rows = []
for path in sorted((HERE / "selections").glob("*.json")):
    selection = json.loads(path.read_text())
    vid = selection["video_id"]
    method = selection["method"]
    video = videos[vid]
    positions = selection["selected_pool_positions"]
    indices = selection["selected_source_frame_indices"]
    times = np.asarray(selection["timestamps_sec"], dtype=float)
    duration = video["duration_sec"]
    k = selection["k"]
    if len(positions) != k or len(set(positions)) != k or positions != sorted(positions):
        raise RuntimeError(f"invalid selection {path}")
    gaps = np.diff(np.r_[0.0, times, duration])
    max_gap = float(gaps.max())
    four = np.histogram(times, bins=4, range=(0, duration))[0].astype(float)
    four /= max(four.sum(), 1)
    entropy = float(-np.sum(four[four > 0] * np.log(four[four > 0])) / np.log(4))
    video_row = {
        "video_id": vid,
        "method": method,
        "k": k,
        "candidate_count": selection["candidate_count"],
        "mean_k": k,
        "first_sec": float(times[0]),
        "last_sec": float(times[-1]),
        "mean_max_gap_sec": max_gap,
        "temporal_entropy_4bin": entropy,
        "endpoint_start_selected": bool(np.any(times == 0.0)),
        "endpoint_end_selected": bool(np.any(times == video["duration_sec"])),
        "selection_sha256": frozen["files"][path.name],
        "selection_path": str(path),
    }
    videos_rows.append(video_row)
    for target in gt_target[str(vid)]:
        start, end, class_id = target["start_sec"], target["end_sec"], target["class_id"]
        picked = times[(times >= start) & (times < end)]
        instances.append({
            "video_id": vid,
            "method": method,
            "gt_instance": target["target_instance"],
            "class_id": class_id,
            "start_sec": start,
            "end_sec": end,
            "duration_sec": end - start,
            "repeated_original_phase": target["repeated_original_phase"],
            "selected_unique_frames": len(picked),
            "selected_timestamps": picked.tolist(),
            "zero_selected": len(picked) == 0,
            "at_least_2": len(picked) >= 2,
            "at_least_4": len(picked) >= 4,
            "nearest_start_sec": float(np.min(np.abs(times - start))),
            "nearest_end_sec": float(np.min(np.abs(times - end))),
            "both_boundaries_2s": bool(np.min(np.abs(times - start)) <= 2 and np.min(np.abs(times - end)) <= 2),
            "both_boundaries_5s": bool(np.min(np.abs(times - start)) <= 5 and np.min(np.abs(times - end)) <= 5),
        })

summary = []
methods = frozen["methods"]
for method in methods:
    vrows = [r for r in videos_rows if r["method"] == method]
    irows = [r for r in instances if r["method"] == method]
    repeats = [r for r in irows if r["repeated_original_phase"]]
    summary.append({
        "method": method,
        "videos": len(vrows),
        "gt_instances": len(irows),
        "mean_k": float(np.mean([r["k"] for r in vrows])),
        "zero_selected": sum(r["zero_selected"] for r in irows),
        "at_least_2": sum(r["at_least_2"] for r in irows),
        "at_least_4": sum(r["at_least_4"] for r in irows),
        "both_boundaries_2s": sum(r["both_boundaries_2s"] for r in irows),
        "both_boundaries_5s": sum(r["both_boundaries_5s"] for r in irows),
        "mean_video_max_gap_sec": float(np.mean([r["mean_max_gap_sec"] for r in vrows])),
        "max_video_max_gap_sec": float(np.max([r["mean_max_gap_sec"] for r in vrows])),
        "mean_temporal_entropy_4bin": float(np.mean([r["temporal_entropy_4bin"] for r in vrows])),
        "start_endpoints": sum(r["endpoint_start_selected"] for r in vrows),
        "end_endpoints": sum(r["endpoint_end_selected"] for r in vrows),
        "repeated_original_gt": len(repeats),
        "repeated_original_with_frames": sum(not r["zero_selected"] for r in repeats),
        "repeated_original_at_least_2": sum(r["at_least_2"] for r in repeats),
    })


def write_csv(name: str, rows: list[dict]) -> None:
    path = HERE / "audit" / name
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


(HERE / "audit/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(HERE / "audit/video_audit.json").write_text(json.dumps(videos_rows, indent=2) + "\n")
(HERE / "audit/instance_audit.json").write_text(json.dumps(instances, indent=2) + "\n")
write_csv("summary.csv", summary)
write_csv("video_audit.csv", videos_rows)
write_csv("instance_audit.csv", instances)
(HERE / "audit/AUDIT_COMPLETE.json").write_text(json.dumps({
    "status": "passed",
    "created_unix": time.time(),
    "selection_freeze": "audit/SELECTIONS_FROZEN.json",
    "methods": methods,
    "selection_files": len(frozen["files"]),
    "gt_loaded_after_freeze": True,
}) + "\n")
print("AUDIT_PASSED", json.dumps(summary))
