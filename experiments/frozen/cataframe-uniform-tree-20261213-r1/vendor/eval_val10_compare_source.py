import csv, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

BASE = Path("@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212")
GT_CSV = Path("@@CATAFRAME_ANNOTATIONS@@")
manifest = json.loads((BASE / "val10_manifest.json").read_text())

def load_gt(vids, fps_map):
    gt_by_vid = defaultdict(list)
    with open(GT_CSV) as f:
        for r in csv.DictReader(f):
            vid = int(r["video_id"])
            if vid in vids:
                fps = fps_map[vid]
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
    return gt_by_vid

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

def count_repeated_instances(runs):
    seen = set()
    rep = 0
    for cls, _, _ in runs:
        if cls in seen:
            rep += 1
        seen.add(cls)
    return rep

def count_15_2(segments):
    cnt = 0
    for s in segments:
        if abs(s["start_sec"] - 15.2) < 1e-6 or abs(s["end_sec"] - 15.2) < 1e-6:
            cnt += 1
    # also count unique boundary occurrences of 15.2
    b_cnt = sum(1 for s in segments for x in (s["start_sec"], s["end_sec"]) if abs(x - 15.2) < 1e-6)
    return cnt, b_cnt

def evaluate_run(run_name):
    preds = [json.loads(line) for line in (BASE / run_name / "predictions.jsonl").read_text().splitlines() if line.strip()]
    pred_by_vid = {r["video_id"]: r for r in preds}
    fps_map = {vid: r["sampling"]["native_fps"] for vid, r in pred_by_vid.items()}
    gt_by_vid = load_gt(set(pred_by_vid.keys()), fps_map)

    cm = np.zeros((10, 11), dtype=np.int64)
    tot_f1 = {t: [0, 0, 0] for t in (0.10, 0.25, 0.50)}
    tot_b = {tol: [0, 0, 0, [], []] for tol in (5.0, 10.0, 15.0)}
    rows = []
    tot_gt_rep = 0
    tot_pred_rep = 0
    tot_15_2_segs = 0
    tot_15_2_vids = 0
    tot_invalid = 0
    tot_uncov_sec = 0.0

    for v in manifest["videos"]:
        vid = v["video_id"]
        rec = pred_by_vid[vid]
        fps = rec["sampling"]["native_fps"]
        nf = rec["sampling"]["native_total_frames"]
        gt_arr = gt_to_frame_labels(gt_by_vid[vid], nf)
        pr_arr = segments_to_frame_labels(rec["segments"], nf, fps)
        mask = gt_arr > 0
        gt_l, pr_l = gt_arr[mask], pr_arr[mask]
        acc = float((gt_l == pr_l).mean())
        for t_v, p_v in zip(gt_l, pr_l):
            cm[t_v - 1, p_v] += 1

        p_runs = compress_runs(pr_arr)
        g_runs = compress_runs(gt_arr)
        ed = edit_score([x[0] for x in p_runs], [x[0] for x in g_runs])
        f1s = {}
        for thr in (0.10, 0.25, 0.50):
            tp, fp, fn, f1v = segmental_f1(p_runs, g_runs, thr)
            f1s[thr] = f1v
            tot_f1[thr][0] += tp; tot_f1[thr][1] += fp; tot_f1[thr][2] += fn
        for tol in (5.0, 10.0, 15.0):
            tp, fp, fn, errs, nerrs = boundary_metrics(p_runs, g_runs, fps, tol)
            tot_b[tol][0] += tp; tot_b[tol][1] += fp; tot_b[tol][2] += fn
            tot_b[tol][3].extend(errs); tot_b[tol][4].extend(nerrs)

        g_rep = count_repeated_instances(g_runs)
        p_rep = count_repeated_instances(p_runs)
        tot_gt_rep += g_rep
        tot_pred_rep += p_rep
        c15_seg, c15_b = count_15_2(rec["segments"])
        tot_15_2_segs += c15_seg
        if c15_seg > 0:
            tot_15_2_vids += 1
        tot_invalid += len(rec["invalid_segments"])
        tot_uncov_sec += rec["uncovered_total_sec"]

        rows.append({
            "video_id": vid, "dur": v["duration_sec"],
            "gt_segs": len(g_runs), "pred_segs": len(p_runs),
            "gt_rep": g_rep, "pred_rep": p_rep,
            "invalid": len(rec["invalid_segments"]),
            "uncov_sec": rec["uncovered_total_sec"],
            "has_15_2": c15_seg > 0, "cnt_15_2_vals": c15_b,
            "acc": acc, "edit": ed,
            "f1_10": f1s[0.10], "f1_25": f1s[0.25], "f1_50": f1s[0.50],
            "gen_sec": rec["gen_sec"], "peak_gib": rec["peak_allocated_gib"],
            "gt_timeline": [(g["phase_id"], round(g["start_sec"], 1), round(g["end_sec"], 1)) for g in gt_by_vid[vid]],
            "pred_timeline": [(s["phase_id"], round(s["start_sec"], 1), round(s["end_sec"], 1)) for s in rec["segments"]],
        })

    tot_eval = int(cm.sum())
    micro_acc = int(sum(cm[i, i + 1] for i in range(10))) / tot_eval
    f1_cls = []
    per_phase = []
    for c in range(1, 11):
        tp = int(cm[c - 1, c])
        fp = int(cm[:, c].sum()) - tp
        fn = int(cm[c - 1, :].sum()) - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec_c = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec_c / (prec + rec_c) if (prec + rec_c) else 0.0
        f1_cls.append(f1)
        per_phase.append((c, int(cm[c - 1, :].sum()), prec, rec_c, f1))

    pooled_f1 = {}
    for t in (0.10, 0.25, 0.50):
        tp, fp, fn = tot_f1[t]
        pooled_f1[int(t*100)] = (2*tp/(2*tp+fp+fn)*100.0 if (2*tp+fp+fn) else 0.0, tp, fp, fn)

    b_summary = {}
    for tol in (5.0, 10.0, 15.0):
        tp, fp, fn, errs, nerrs = tot_b[tol]
        p = tp/(tp+fp) if (tp+fp) else 0.0
        r = tp/(tp+fn) if (tp+fn) else 0.0
        f1b = 2*p*r/(p+r) if (p+r) else 0.0
        b_summary[int(tol)] = dict(tp=tp, fp=fp, fn=fn, p=p, r=r, f1=f1b,
                                   matched_mae=float(np.mean(errs)) if errs else float("nan"),
                                   global_mae=float(np.mean(nerrs)),
                                   global_med=float(np.median(nerrs)))

    return {
        "run": run_name,
        "micro_acc": micro_acc,
        "mean_vid_acc": float(np.mean([r["acc"] for r in rows])),
        "macro_f1": float(np.mean(f1_cls)),
        "mean_edit": float(np.mean([r["edit"] for r in rows])),
        "pooled_f1": pooled_f1,
        "video_mean_f1": {10: float(np.mean([r["f1_10"] for r in rows])), 25: float(np.mean([r["f1_25"] for r in rows])), 50: float(np.mean([r["f1_50"] for r in rows]))},
        "boundary": b_summary,
        "tot_gt_rep": tot_gt_rep, "tot_pred_rep": tot_pred_rep,
        "tot_15_2_vids": tot_15_2_vids, "tot_15_2_segs": tot_15_2_segs,
        "tot_invalid": tot_invalid, "tot_uncov_sec": round(tot_uncov_sec, 2),
        "per_phase": per_phase,
        "rows": rows,
        "cm": cm.tolist(),
    }

r1 = evaluate_run("run_v1")
r2 = evaluate_run("run_v2")

print("=== V1 vs V2 OVERALL COMPARISON (VAL10) ===")
for r in (r1, r2):
    print(f"\n[{r['run']}]")
    print(f"  Frame Acc (micro): {r['micro_acc']:.4f} | Video-mean Acc: {r['mean_vid_acc']:.4f} | 10-class Macro-F1: {r['macro_f1']:.4f} | Edit: {r['mean_edit']:.2f}")
    print(f"  Seg F1@10/25/50 (pooled): {r['pooled_f1'][10][0]:.2f} / {r['pooled_f1'][25][0]:.2f} / {r['pooled_f1'][50][0]:.2f}")
    print(f"  Seg F1@10/25/50 (v-mean): {r['video_mean_f1'][10]:.2f} / {r['video_mean_f1'][25]:.2f} / {r['video_mean_f1'][50]:.2f}")
    print(f"  Repeated phase instances: pred={r['tot_pred_rep']} / gt={r['tot_gt_rep']} (missed={r['tot_gt_rep']-r['tot_pred_rep']})")
    print(f"  Invalid segments: {r['tot_invalid']} | Total uncovered: {r['tot_uncov_sec']}s | 15.2s boundary videos: {r['tot_15_2_vids']}/10")
    for tol in (5, 10, 15):
        b = r["boundary"][tol]
        print(f"  Boundary +- {tol:2d}s: TP={b['tp']:2d} FP={b['fp']:2d} FN={b['fn']:2d} F1={b['f1']:.3f} matched_MAE={b['matched_mae']:.2f}s global_MAE={b['global_mae']:.2f}s(med={b['global_med']:.2f}s)")

print("\n=== PER-VIDEO V1 vs V2 ===")
print("VID   Dur |  v1_Acc  v2_Acc   dAcc | v1_Ed v2_Ed | v1_F25 v2_F25 | v1_15.2 v2_15.2 | v1_Inv/Unc v2_Inv/Unc")
for a, b in zip(r1["rows"], r2["rows"]):
    print(f"{a['video_id']:3d} {a['dur']:5.1f} | {a['acc']:7.3f} {b['acc']:7.3f} {b['acc']-a['acc']:+6.3f} | {a['edit']:5.1f} {b['edit']:5.1f} | {a['f1_25']:6.1f} {b['f1_25']:6.1f} | {str(a['has_15_2']):>7s} {str(b['has_15_2']):>7s} | {a['invalid']}/{a['uncov_sec']:4.1f}s   {b['invalid']}/{b['uncov_sec']:4.1f}s")

print("\n=== PER-PHASE F1 V1 vs V2 ===")
for (c, s, p1, rc1, f1_1), (_, _, p2, rc2, f1_2) in zip(r1["per_phase"], r2["per_phase"]):
    print(f"  P{c:2d} (supp={s:5d}): v1 P={p1:.3f}/R={rc1:.3f}/F1={f1_1:.3f}  ->  v2 P={p2:.3f}/R={rc2:.3f}/F1={f1_2:.3f} (dF1={f1_2-f1_1:+.3f})")

print("\n=== V2 ALL 10 TIMELINES ===")
for b in r2["rows"]:
    print(f"VID {b['video_id']} (dur={b['dur']:.1f}s, acc={b['acc']:.3f}, edit={b['edit']:.1f}, F1@25={b['f1_25']:.1f}, uncov={b['uncov_sec']:.1f}s):")
    print(f"  GT  : {b['gt_timeline']}")
    print(f"  PRED: {b['pred_timeline']}")

(BASE / "val10_v1_vs_v2_comparison.json").write_text(json.dumps({"v1": r1, "v2": r2}, indent=2) + "\n")
