#!/usr/bin/env python3
"""Freeze a 30-job CPU-gated pilot: uniform, CER, and random control on val10."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
FEATURE_CSV = REPO / "cataframe-rel4-launch-20261212/val10_evidence_analysis_r1/artifacts/candidate_pixel_feature_statistics.csv"
VAL_MANIFEST = REPO / "cataframe-chapter3-evidence-20261212-r1/manifests/val10_manifest.json"
K = 128
METHODS = ("uniform", "cer_q375", "random_q375")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, obj: object) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


by_video: dict[int, list[dict]] = {}
with FEATURE_CSV.open(newline="") as f:
    for row in csv.DictReader(f):
        by_video.setdefault(int(row["video_id"]), []).append(row)
for rows in by_video.values():
    rows.sort(key=lambda r: int(r["pool_position"]))

videos = {int(v["video_id"]): v for v in json.loads(VAL_MANIFEST.read_text())["videos"]}
if sorted(by_video) != sorted(videos):
    raise AssertionError("feature and video manifests differ")
jobs = []
gate_rows = []
for vid in sorted(videos):
    selected_paths = {}
    for method in METHODS:
        selection_path = ROOT / "selections" / f"{method}__k{K}__vid{vid}.json"
        selection = json.loads(selection_path.read_text())
        indices = selection["selected_source_frame_indices"]
        positions = selection["selected_pool_positions"]
        timestamps = selection["timestamps_sec"]
        if len(indices) != K or len(set(indices)) != K or len(set(positions)) != K:
            raise AssertionError(f"{vid} {method}: K/uniqueness failure")
        if positions != sorted(positions) or timestamps != sorted(timestamps):
            raise AssertionError(f"{vid} {method}: chronology failure")
        if timestamps[0] != 0.0 or abs(timestamps[-1] - videos[vid]["duration_sec"]) > 0.061:
            raise AssertionError(f"{vid} {method}: endpoint failure")
        job_id = f"CER__{method}__k{K}__vid{vid}"
        selected_paths[method] = selection_path
        manifest = {
            "job_id": job_id,
            "phase": "CER",
            "method": method,
            "video_id": vid,
            "candidate_count": len(by_video[vid]),
            "candidate_pool": "Frozen existing native-1fps feature/image pool",
            "pool_positions": positions,
            "frame_indices": indices,
            "timestamps_sec": timestamps,
            "actual_unique_k": K,
            "processor_resolution": [256, 192],
            "expected_video_grid_thw": [[K // 2, 12, 16]],
            "temporal_pairs": [indices[i:i + 2] for i in range(0, K, 2)],
            "temporal_pair_rule": "Contiguous pairs in the final chronological model-input sequence; source-frame adjacency is not required.",
            "coverage_constraint": "maximum gap including video edges is no larger than the same-K uniform baseline",
            "coverage_stats": selection["stats"],
            "selection_sha256": sha(selection_path),
            "selection_path": str(selection_path),
            "gt_conditioned": False,
            "oracle_diagnostic": False,
        }
        manifest_path = ROOT / "manifests" / f"{job_id}.json"
        dump(manifest_path, manifest)
        job = {
            "job_id": job_id,
            "phase": "CER",
            "method": method,
            "video_id": vid,
            "selection_path": f"@@CATAFRAME_RUNS_ROOT@@/cataframe-cer-20261212-r1/manifests/{job_id}.json",
            "priority": {"uniform": 0, "cer_q375": 1, "random_q375": 2}[method],
            "attempt": 1,
        }
        dump(ROOT / "jobs" / f'{job["priority"]}_{job_id}.json', job)
        jobs.append(job)
        gate_rows.append({
            "job_id": job_id,
            "video_id": vid,
            "method": method,
            "k": K,
            "unique_k": len(set(indices)),
            "grid": str([[K // 2, 12, 16]]),
            "resolution": "256x192",
            "max_gap_sec": selection["stats"]["max_gap_including_edges_sec"],
            "baseline_max_gap_sec": selection["stats"]["baseline_max_gap_sec"],
            "coverage_guarantee_holds": selection["stats"]["coverage_guarantee_holds"],
            "selection_sha256": sha(ROOT / "manifests" / f"{job_id}.json"),
        })

summary = {}
summary_csv = ROOT / "audit" / "summary.csv"
with summary_csv.open(newline="") as f:
    for row in csv.DictReader(f):
        if int(row["k"]) == K:
            summary[row["method"]] = row
protocol = {
    "status": "frozen_offline_pending_gpu_idle",
    "phase": "CER-CPU-pilot",
    "scope": "Four-class val10 full-video evidence selection pilot only",
    "model": "@@CATAFRAME_MODEL_PATH@@",
    "dtype": "bfloat16",
    "quantization": None,
    "prompt_version": "frozen val10 v2 prompt from existing rel4 pipeline",
    "space": [256, 192],
    "do_resize": False,
    "max_new_tokens": 4096,
    "do_sample": False,
    "temperature": None,
    "top_p": None,
    "top_k": None,
    "k": K,
    "arms": list(METHODS),
    "jobs": len(jobs),
    "q_limit": 0.375,
    "coverage_rule": "The move interval of every internal anchor is restricted so that the maximum edge/inter-frame gap never exceeds the same-K uniform baseline.",
    "pair_rule": "Every two adjacent entries in the final chronological input sequence form one Qwen temporal patch; native source-frame adjacency is not required.",
    "gt_policy": "GT is not included in any manifest or selector input and is used only for the saved post-hoc CPU audit.",
    "cpu_gate": {
        "k_unique_contiguous_chronology": True,
        "expected_grid_shape": [K // 2, 12, 16],
        "expected_processor_resolution": [256, 192],
        "remote_processor_equivalence_pending": True,
        "instance_audit": {
            "uniform": {key: summary["uniform"][key] for key in ("zero_selected", "both_boundaries_2s", "both_boundaries_5s", "mean_video_max_gap_sec")},
            "cer_q375": {key: summary["cer_q375"][key] for key in ("zero_selected", "both_boundaries_2s", "both_boundaries_5s", "mean_video_max_gap_sec")},
            "random_q375": {key: summary["random_q375"][key] for key in ("zero_selected", "both_boundaries_2s", "both_boundaries_5s", "mean_video_max_gap_sec")},
        },
    },
    "selection_hashes": {f"{job['job_id']}.json": sha(ROOT / "manifests" / f"{job['job_id']}.json") for job in jobs},
}
dump(ROOT / "PILOT_PROTOCOL.json", protocol)
dump(ROOT / "CPU_PILOT_GATE.json", {"status": "offline_gate_passed_remote_processor_pending", "jobs": len(jobs), "rows": gate_rows})
print(json.dumps({"jobs": len(jobs), "protocol": str(ROOT / "PILOT_PROTOCOL.json"), "remote_pending": "processor equivalence and GPU availability"}, indent=2))
