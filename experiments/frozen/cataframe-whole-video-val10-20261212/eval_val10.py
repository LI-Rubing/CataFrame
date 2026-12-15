import csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

BASE = Path("@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212")
GT_CSV = Path("@@CATAFRAME_ANNOTATIONS@@")
manifest = json.loads((BASE / "val10_manifest.json").read_text())
preds = [json.loads(line) for line in (BASE / "run_v1" / "predictions.jsonl").read_text().splitlines() if line.strip()]
pred_by_vid = {r["video_id"]: r for r in preds}
assert len(pred_by_vid) == 10

gt_by_vid = defaultdict(list)
with open(GT_CSV) as f:
    for r in csv.DictReader(f):
        vid = int(r["video_id"])
        if vid in pred_by_vid:
            fps = pred_by_vid[vid]["sampling"]["native_fps"]
            gt_by_vid[vid].append({
                "phase_id": int(r["phase_id"]),
                "phase_name": r["phase_name"],
                "start_frame": int(r["start_frame"]),
                "end_frame": int(r["end_frame"]),
                "start_sec": int(r["start_frame"]) / fps,
                "end_sec": (int(r["end_frame"]) + 1) / fps,
            })
for vid in gt_by_vid:
    gt_by_vid[vid].sort(key=lambda x: x["start_frame"])

def segments_to_frame_labels(segments, n_frames, fps):
    arr = np.zeros(n_frames, dtype=np.int32)
    for seg in segments:
        s_idx = max(0, int(round(seg["start_sec"] * fps)))
        e_idx = min(n_frames, int(round(seg["end_sec"] * fps)))
        if e_idx > s_idx:
            arr[s_idx:e_idx] = seg["phase_id"]
    return arr

def gt_to_frame_labels(gt_segs, n_frames):
    arr = np.zeros(n_frames, dtype=np.int32)
    for seg in gt_segs:
        arr[seg["start_frame"] : seg["end_frame"] + 1] = seg["phase_id"]
    return arr

def compress_runs(labels):
    runs, cur, start = [], 0, 0
    for i, v in enumerate(labels):
        v = int(v)
        if v != cur:
            if cur != 0:
                runs.append((cur, start, i))
            cur, start = v, i
    if cur != 0:
        runs.append((cur, start, len(labels)))
    return runs

def edit_score(p_seq, g_seq):
    m, n = len(p_seq), len(g_seq)
    if m == 0 and n == 0: return 100.0
    if m == 0 or n == 0: return 0.0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if p_seq[i - 1] == g_seq[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return (1.0 - dp[m][n] / max(m, n)) * 100.0

def segmental_f1(p_runs, g_runs, overlap_thr):
    tp, fp, matched_g = 0, 0, set()
    for p_cls, ps, pe in p_runs:
        best_iou, best_j = 0.0, -1
        for j, (g_cls, gs, ge) in enumerate(g_runs):
            if g_cls != p_cls or j in matched_g:
                continue
            inter = max(0, min(pe, ge) - max(ps, gs))
            union = max(pe, ge) - min(ps, gs)
            iou = inter / union if union > 0 else 0.0
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= overlap_thr and best_j >= 0:
            tp += 1
            matched_g.add(best_j)
        else:
            fp += 1
    fn = len(g_runs) - len(matched_g)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return tp, fp, fn, f1 * 100.0

def boundary_metrics(p_runs, g_runs, fps, tol_sec):
    p_b = sorted(ps / fps for _, ps, _ in p_runs)
    g_b = sorted(gs / fps for _, gs, _ in g_runs)
    matched_g, errs, tp, fp = set(), [], 0, 0
    for pb in p_b:
        best_err, best_j = tol_sec + 1.0, -1
        for j, gb in enumerate(g_b):
            if j in matched_g: continue
            err = abs(pb - gb)
            if err <= tol_sec and err < best_err:
                best_err, best_j = err, j
        if best_j >= 0:
            tp += 1
            matched_g.add(best_j)
            errs.append(best_err)
        else:
            fp += 1
    fn = len(g_b) - len(matched_g)
    nearest_errs = [min(abs(gb - pb) for pb in p_b) for gb in g_b] if p_b else []
    return tp, fp, fn, errs, nearest_errs

cm = np.zeros((10, 11), dtype=np.int64)
per_video_rows = []
tot_f1_counts = {t: [0, 0, 0] for t in (0.10, 0.25, 0.50)}
tot_b_counts = {tol: [0, 0, 0, [], []] for tol in (5.0, 10.0, 15.0)}

for v in manifest["videos"]:
    vid = v["video_id"]
    rec = pred_by_vid[vid]
    fps = rec["sampling"]["native_fps"]
    nf = rec["sampling"]["native_total_frames"]
    gt_arr = gt_to_frame_labels(gt_by_vid[vid], nf)
    pr_arr = segments_to_frame_labels(rec["segments"], nf, fps)

    mask = gt_arr > 0
    gt_l, pr_l = gt_arr[mask], pr_arr[mask]
    acc = float((gt_l == pr_l).mean()) if len(gt_l) else 0.0
    present = sorted(set(int(x) for x in gt_l))
    f1_list = []
    for c in present:
        tp = int(((gt_l == c) & (pr_l == c)).sum())
        fp = int(((gt_l != c) & (pr_l == c)).sum())
        fn = int(((gt_l == c) & (pr_l != c)).sum())
        f1_list.append(2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.0)
    vid_mf1 = float(np.mean(f1_list)) if f1_list else 0.0

    for t_val, p_val in zip(gt_l, pr_l):
        cm[t_val - 1, p_val] += 1

    p_runs = compress_runs(pr_arr)
    g_runs = compress_runs(gt_arr)
    ed = edit_score([x[0] for x in p_runs], [x[0] for x in g_runs])
    f1s = {}
    for thr in (0.10, 0.25, 0.50):
        tp, fp, fn, f1v = segmental_f1(p_runs, g_runs, thr)
        f1s[thr] = f1v
        tot_f1_counts[thr][0] += tp
        tot_f1_counts[thr][1] += fp
        tot_f1_counts[thr][2] += fn

    b_res = {}
    for tol in (5.0, 10.0, 15.0):
        tp, fp, fn, errs, nerrs = boundary_metrics(p_runs, g_runs, fps, tol)
        b_res[tol] = (tp, fp, fn, float(np.mean(errs)) if errs else float("nan"), float(np.mean(nerrs)) if nerrs else float("nan"))
        tot_b_counts[tol][0] += tp
        tot_b_counts[tol][1] += fp
        tot_b_counts[tol][2] += fn
        tot_b_counts[tol][3].extend(errs)
        tot_b_counts[tol][4].extend(nerrs)

    per_video_rows.append({
        "video_id": vid, "surgeon": v["surgeon"], "exp": v["experience"], "dur": v["duration_sec"],
        "frames": rec["sampling"]["actual_num_frames"], "in_tok": rec["input_tokens"], "out_tok": rec["output_tokens"],
        "gen_sec": rec["gen_sec"], "peak_gib": rec["peak_allocated_gib"],
        "gt_segs": len(g_runs), "pred_segs": len(p_runs), "invalid": len(rec["invalid_segments"]),
        "invalid_details": rec["invalid_segments"],
        "uncov_sec": rec["uncovered_total_sec"], "uncov_intervals": rec["uncovered_intervals"],
        "acc": acc, "macro_f1_present": vid_mf1, "edit": ed,
        "f1_10": f1s[0.10], "f1_25": f1s[0.25], "f1_50": f1s[0.50],
        "b10_tp": b_res[10.0][0], "b10_fp": b_res[10.0][1], "b10_fn": b_res[10.0][2],
        "b_mae_nearest": b_res[10.0][4],
        "gt_timeline": [(g["phase_id"], round(g["start_sec"], 1), round(g["end_sec"], 1)) for g in gt_by_vid[vid]],
        "pred_timeline": [(s["phase_id"], round(s["start_sec"], 1), round(s["end_sec"], 1)) for s in rec["segments"]],
    })

tot_frames_eval = int(cm.sum())
tot_correct = int(sum(cm[i, i + 1] for i in range(10)))
overall_acc = tot_correct / tot_frames_eval
per_phase_metrics = []
for c in range(1, 11):
    tp = int(cm[c - 1, c])
    fp = int(cm[:, c].sum()) - tp
    fn = int(cm[c - 1, :].sum()) - tp
    supp = int(cm[c - 1, :].sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_c = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec_c / (prec + rec_c) if (prec + rec_c) else 0.0
    row_copy = cm[c - 1].copy()
    row_copy[c] = -1
    top_conf_col = int(np.argmax(row_copy))
    top_conf_cnt = int(row_copy[top_conf_col])
    per_phase_metrics.append((c, supp, prec, rec_c, f1, top_conf_col, top_conf_cnt))

overall_macro_f1 = float(np.mean([x[4] for x in per_phase_metrics]))
mean_vid_acc = float(np.mean([r["acc"] for r in per_video_rows]))
mean_vid_edit = float(np.mean([r["edit"] for r in per_video_rows]))

print("=== VAL10 OVERALL METRICS (10 VALIDATION VIDEOS, GT-LABELED FRAMES) ===")
print(f"Total GT-labeled frames: {tot_frames_eval} | Frame Acc (micro): {overall_acc:.4f} | Mean Video Acc: {mean_vid_acc:.4f} | 10-class Macro-F1: {overall_macro_f1:.4f}")
print(f"Mean Video Edit Score: {mean_vid_edit:.2f}")
for thr in (0.10, 0.25, 0.50):
    tp, fp, fn = tot_f1_counts[thr]
    f1_micro = (2 * tp / (2 * tp + fp + fn) * 100.0) if (2 * tp + fp + fn) else 0.0
    f1_mean = float(np.mean([r[f"f1_{int(thr*100)}"] for r in per_video_rows]))
    print(f"Segmental F1@{int(thr*100)}: pooled={f1_micro:.2f} (TP={tp}, FP={fp}, FN={fn}) | video-mean={f1_mean:.2f}")

print("\n=== VAL10 BOUNDARY METRICS (PHASE ONSET BOUNDARIES) ===")
for tol in (5.0, 10.0, 15.0):
    tp, fp, fn, errs, nerrs = tot_b_counts[tol]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec_b = tp / (tp + fn) if (tp + fn) else 0.0
    f1b = 2 * prec * rec_b / (prec + rec_b) if (prec + rec_b) else 0.0
    mae_m = float(np.mean(errs)) if errs else float("nan")
    print(f"Tol=+-{tol:4.1f}s | TP={tp:3d} FP={fp:3d} FN={fn:3d} | P={prec:.3f} R={rec_b:.3f} F1={f1b:.3f} | matched_MAE={mae_m:.2f}s | global_nearest_MAE={np.mean(nerrs):.2f}s (median={np.median(nerrs):.2f}s)")

print("\n=== VAL10 PER-PHASE P/R/F1 & TOP CONFUSION ===")
for c, supp, prec, rec_c, f1, conf_col, conf_cnt in per_phase_metrics:
    conf_lbl = "Uncov(0)" if conf_col == 0 else f"P{conf_col}"
    pct = (conf_cnt / supp * 100) if supp else 0.0
    print(f"  Phase {c:2d}: supp={supp:6d} | P={prec:.3f} R={rec_c:.3f} F1={f1:.3f} | top_conf={conf_lbl} ({conf_cnt} frames, {pct:.1f}%)")

print("\n=== VAL10 10x11 CONFUSION MATRIX (rows=GT P1..P10, cols=Pred Uncov, P1..P10) ===")
for i in range(10):
    print(f"  GT P{i+1:2d}: {cm[i].tolist()}")

print("\n=== VAL10 PER-VIDEO SUMMARY ===")
print("VID  Sg Ex   Dur  Frm  InTok  Gen  VRAM | GT Pr Inv Uncov |    Acc   mF1p  Edit F1@10 F1@25 F1@50   bMAE")
for r in per_video_rows:
    print(f"{r['video_id']:4d} {r['surgeon']:2d} {r['exp']:2d} {r['dur']:6.1f} {r['frames']:4d} {r['in_tok']:6d} {r['gen_sec']:4.1f} {r['peak_gib']:5.2f} | {r['gt_segs']:2d} {r['pred_segs']:2d} {r['invalid']:3d} {r['uncov_sec']:5.1f} | {r['acc']:6.3f} {r['macro_f1_present']:6.3f} {r['edit']:5.1f} {r['f1_10']:5.1f} {r['f1_25']:5.1f} {r['f1_50']:5.1f} {r['b_mae_nearest']:6.1f}")

print("\n=== VAL10 FIRST VIDEO (vid=350) RAW RESPONSE ===")
print(pred_by_vid[350]["raw_response"])

print("\n=== ALL 10 VAL VIDEOS GT vs PREDICTED TIMELINES ===")
for r in per_video_rows:
    print(f"VID {r['video_id']} (dur={r['dur']:.1f}s, acc={r['acc']:.3f}, edit={r['edit']:.1f}, F1@25={r['f1_25']:.1f}, inv={r['invalid']}, uncov={r['uncov_sec']:.1f}s):")
    print(f"  GT  : {r['gt_timeline']}")
    print(f"  PRED: {r['pred_timeline']}")
    if r["invalid_details"]:
        print(f"  INVALID: {r['invalid_details']}")

eval_out = {
    "split": "val10",
    "overall": {
        "total_gt_labeled_frames": tot_frames_eval,
        "frame_accuracy_micro": round(overall_acc, 4),
        "video_mean_accuracy": round(mean_vid_acc, 4),
        "macro_f1_10class": round(overall_macro_f1, 4),
        "mean_video_edit_score": round(mean_vid_edit, 2),
        "segmental_f1_pooled": {str(int(t*100)): round((2*tot_f1_counts[t][0]/(2*tot_f1_counts[t][0]+tot_f1_counts[t][1]+tot_f1_counts[t][2])*100.0) if (2*tot_f1_counts[t][0]+tot_f1_counts[t][1]+tot_f1_counts[t][2]) else 0.0, 2) for t in (0.10, 0.25, 0.50)},
        "confusion_matrix_10x11": cm.tolist(),
    },
    "per_phase": [dict(phase_id=c, support=s, precision=round(p,4), recall=round(rc,4), f1=round(f1,4), top_conf_pred=cc, top_conf_frames=cnt) for c, s, p, rc, f1, cc, cnt in per_phase_metrics],
    "per_video": per_video_rows,
}
(BASE / "val10_evaluation_summary.json").write_text(json.dumps(eval_out, indent=2) + "\n")
