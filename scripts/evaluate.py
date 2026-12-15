#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cataframe.evaluation import compress_runs, confusion_metrics, edit_score, segmental_f1, segments_to_frame_labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predictions after inference.")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path, help="CSV with video_id, phase_id, start_frame, end_frame")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    predictions = [json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()]
    gt: dict[int, list[dict]] = {}
    with args.annotations.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            gt.setdefault(int(row["video_id"]), []).append(row)
    rows = []
    for prediction in predictions:
        video_id = int(prediction["video_id"])
        fps = float(prediction["sampling"]["native_fps"])
        n_frames = int(prediction["sampling"]["native_total_frames"])
        ground_truth = [0] * n_frames
        for annotation in gt[video_id]:
            phase = int(annotation["phase_id"])
            start = int(annotation["start_frame"])
            end = int(annotation["end_frame"]) + 1
            ground_truth[start:end] = phase
        ground_truth = [int(x) for x in ground_truth]
        predicted = segments_to_frame_labels(prediction["segments"], n_frames, fps).tolist()
        frame_metrics = confusion_metrics(np.asarray(ground_truth), np.asarray(predicted))
        predicted_runs = compress_runs(predicted)
        gt_runs = compress_runs(ground_truth)
        f_counts = {threshold: segmental_f1(predicted_runs, gt_runs, threshold) for threshold in (0.10, 0.25, 0.50)}
        rows.append(
            {
                "video_id": video_id,
                "method": prediction.get("method", "unknown"),
                "accuracy": frame_metrics["accuracy"],
                "macro_f1": frame_metrics["macro_f1"],
                "edit": edit_score([x[0] for x in predicted_runs], [x[0] for x in gt_runs]) / 100,
                **{f"F1@{int(threshold * 100)}": value[3] / 100 for threshold, value in f_counts.items()},
                "parse_error": prediction.get("parse_error"),
                "actual_k": prediction["sampling"]["actual_num_frames"],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
