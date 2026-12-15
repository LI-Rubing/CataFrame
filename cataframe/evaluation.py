"""Post-hoc rel4 evaluator. Never import from selection or inference code."""
from __future__ import annotations

from typing import Iterable

import numpy as np


def segments_to_frame_labels(segments: Iterable[dict], n_frames: int, fps: float) -> np.ndarray:
    labels = np.zeros(n_frames, dtype=np.int32)
    for segment in segments:
        start = int(round(float(segment["start_sec"]) * fps))
        end = int(round(float(segment["end_sec"]) * fps))
        start = max(0, min(start, n_frames - 1))
        end = max(start + 1, min(end, n_frames))
        labels[start:end] = int(segment["phase_id"])
    return labels


def compress_runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    runs: list[tuple[int, int, int]] = []
    current, start = 0, 0
    for index, value in enumerate(labels):
        value = int(value)
        if value != current:
            if current != 0:
                runs.append((current, start, index))
            current, start = value, index
    if current != 0:
        runs.append((current, start, len(labels)))
    return runs


def edit_score(predicted_sequence: list[int], ground_truth_sequence: list[int]) -> float:
    m, n = len(predicted_sequence), len(ground_truth_sequence)
    if m == 0 and n == 0:
        return 100.0
    if m == 0 or n == 0:
        return 0.0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if predicted_sequence[i - 1] == ground_truth_sequence[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return (1.0 - dp[m][n] / max(m, n)) * 100.0


def segmental_f1(predicted_runs, ground_truth_runs, overlap_threshold: float) -> tuple[int, int, int, float]:
    true_positives = 0
    false_positives = 0
    matched_gt: set[int] = set()
    for predicted_class, predicted_start, predicted_end in predicted_runs:
        best_iou, best_index = 0.0, -1
        for index, (gt_class, gt_start, gt_end) in enumerate(ground_truth_runs):
            if gt_class != predicted_class or index in matched_gt:
                continue
            intersection = max(0, min(predicted_end, gt_end) - max(predicted_start, gt_start))
            union = max(predicted_end, gt_end) - min(predicted_start, gt_start)
            iou = intersection / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou, best_index = iou, index
        if best_iou >= overlap_threshold and best_index >= 0:
            true_positives += 1
            matched_gt.add(best_index)
        else:
            false_positives += 1
    false_negatives = len(ground_truth_runs) - len(matched_gt)
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return true_positives, false_positives, false_negatives, f1 * 100.0


def confusion_metrics(ground_truth: np.ndarray, predicted: np.ndarray, n_classes: int = 5):
    mask = ground_truth > 0
    matrix = np.bincount(ground_truth[mask] * n_classes + predicted[mask], minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    correct = int(np.count_nonzero(ground_truth[mask] == predicted[mask]))
    total = int(mask.sum())
    per_class = []
    for class_id in range(1, n_classes):
        tp = int(matrix[class_id, class_id])
        fp = int(matrix[:, class_id].sum() - tp)
        fn = int(matrix[class_id, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"class_id": class_id, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1})
    return {
        "accuracy": correct / total if total else None,
        "macro_f1": float(np.mean([row["f1"] for row in per_class])),
        "confusion": matrix.tolist(),
        "per_class": per_class,
    }
