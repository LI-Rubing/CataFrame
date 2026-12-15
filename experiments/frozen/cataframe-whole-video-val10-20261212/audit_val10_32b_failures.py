#!/usr/bin/env python3
"""Read-only, CPU-only failure analysis for val10 whole-video Qwen3-VL-32B v2.

Zero GPU calls, zero new model inference, zero edits to existing artifacts.
Outputs all audit tables, JSON summaries, timeline alignment plots, and visual
frame strips into @@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212/audit_32b_v2/.
"""
from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image, ImageDraw

VAL_DIR = Path("@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212")
GT_CSV = Path("@@CATAFRAME_ANNOTATIONS@@")
OUT_DIR = VAL_DIR / "audit_32b_v2"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

PHASE_NAMES = {
    1: "Incision", 2: "Viscous inj", 3: "Rhexis", 4: "Hydrodissect",
    5: "Phaco", 6: "I&A", 7: "Polish", 8: "IOL setup",
    9: "Viscous rem", 10: "Tonify/Abx",
}
PHASE_COLORS = {
    1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 5: "#9467bd",
    6: "#8c564b", 7: "#e377c2", 8: "#7f7f7f", 9: "#bcbd22", 10: "#17becf",
}

manifest = json.loads((VAL_DIR / "val10_manifest.json").read_text())
VIDS = [v["video_id"] for v in manifest["videos"]]
VMAP = {v["video_id"]: v for v in manifest["videos"]}

# Load GT segments (frame-accurate; left-closed right-open [start_sec, end_sec))
gt_by_vid = defaultdict(list)
with open(GT_CSV) as f:
    for r in csv.DictReader(f):
        vid = int(r["video_id"])
        if vid in VMAP:
            fps = VMAP[vid]["fps"]
            sf, ef = int(r["start_frame"]), int(r["end_frame"])
            gt_by_vid[vid].append({
                "video_id": vid,
                "phase_id": int(r["phase_id"]),
                "phase_name": r["phase_name"],
                "start_frame": sf,
                "end_frame": ef,
                "start_sec": sf / fps,
                "end_sec": (ef + 1) / fps,
                "dur_sec": (ef - sf + 1) / fps,
            })

for vid in VIDS:
    gt_by_vid[vid].sort(key=lambda x: x["start_frame"])
    seen = Counter()
    for idx, seg in enumerate(gt_by_vid[vid]):
        pid = seg["phase_id"]
        seen[pid] += 1
        seg["gt_idx"] = idx
        seg["occ_num"] = seen[pid]
        seg["is_repeated"] = (seen[pid] > 1)

# Load 1fps candidate pool metadata for each video
pool_1fps = {}
for vid in VIDS:
    mpath = VAL_DIR / "exported_1fps_jpegs" / f"vid_{vid}" / "meta.json"
    pool_1fps[vid] = json.loads(mpath.read_text())

def load_jl(path: Path) -> dict[int, dict]:
    return {json.loads(l)["video_id"]: json.loads(l) for l in path.read_text().splitlines() if l.strip()}

u025 = load_jl(VAL_DIR / "run_32b_v2_fps0.25/predictions.jsonl")
u_match_sub = load_jl(VAL_DIR / "bench_8gpu_32b_selectors/results/uniform_match_maxinfo_fast/predictions.jsonl")
u_match_mi = {vid: (u_match_sub[vid] if vid in u_match_sub else u025[vid]) for vid in VIDS}

METHODS = [
    ("uniform_1.0", "reference", load_jl(VAL_DIR / "run_32b_v2_fps1.0/predictions.jsonl")),
    ("uniform_0.5", "reference", load_jl(VAL_DIR / "run_32b_v2_fps0.5/predictions.jsonl")),
    ("uniform_0.25", "query-agnostic", u025),
    ("ktv_stage1", "query-agnostic", load_jl(VAL_DIR / "bench_8gpu_32b_selectors/results/ktv_stage1/predictions.jsonl")),
    ("maxinfo_fast", "query-agnostic", load_jl(VAL_DIR / "bench_8gpu_32b_selectors/results/maxinfo_fast/predictions.jsonl")),
    ("uniform_match_maxinfo", "matched-ctrl", u_match_mi),
    ("medr_reimpl", "event-driven", load_jl(VAL_DIR / "bench_8gpu_32b_selectors/results/medr_reimpl/predictions.jsonl")),
    ("surg_adaptive", "event+clarity", load_jl(VAL_DIR / "sota_selectors_32b_budget025/pred_surg_adaptive/predictions.jsonl")),
    ("qca_hf_blip", "query-aware", load_jl(VAL_DIR / "bench_8gpu_32b_selectors/results/qca_hf_blip/predictions.jsonl")),
    ("dafs_upstream", "query-aware", load_jl(VAL_DIR / "sota_selectors_32b_budget025/pred_dafs_upstream/predictions.jsonl")),
    ("focus_blip_hf", "query-aware", load_jl(VAL_DIR / "sota_selectors_32b_budget025/pred_focus_blip_hf/predictions.jsonl")),
    ("blip_topk_hf", "query-aware", load_jl(VAL_DIR / "sota_selectors_32b_budget025/pred_blip_topk_hf/predictions.jsonl")),
]

# =========================================================================
# 1. INTEGRITY, PROTOCOL & PARSING AUDIT
# =========================================================================
integrity = {}
for mname, tax, recs in METHODS:
    has_prompt_txt = sum(1 for v in VIDS if isinstance(recs[v].get("prompt"), str) and len(recs[v]["prompt"]) > 0)
    has_grid_thw = sum(1 for v in VIDS if recs[v].get("video_grid_thw") is not None)
    has_raw_resp = sum(1 for v in VIDS if isinstance(recs[v].get("raw_response"), str) and len(recs[v]["raw_response"]) > 0)
    parse_errs = sum(1 for v in VIDS if recs[v].get("parse_error") is not None)
    inv_segs = sum(len(recs[v].get("invalid_segments") or []) for v in VIDS)
    clamped_segs = sum(sum(1 for s in recs[v]["segments"] if s.get("was_clamped")) for v in VIDS)
    hit_max = sum(1 for v in VIDS if recs[v].get("hit_max_new_tokens"))
    res_set = sorted(set(tuple(recs[v]["sampling"]["resized_resolution"]) for v in VIDS))
    in_toks = [recs[v]["input_tokens"] for v in VIDS]
    out_toks = [recs[v]["output_tokens"] for v in VIDS]
    dup_ts = sum(len(recs[v]["sampling"]["frame_timestamps_sec"]) - len(set(recs[v]["sampling"]["frame_timestamps_sec"])) for v in VIDS)

    # Check overlapping or non-chronological predicted segments
    overlap_vids, overlap_pairs, nonmono_vids = 0, 0, 0
    for v in VIDS:
        segs = recs[v]["segments"]
        ov = 0
        nm = 0
        for i in range(len(segs) - 1):
            if segs[i + 1]["start_sec"] < segs[i]["start_sec"] - 1e-6:
                nm += 1
            if segs[i + 1]["start_sec"] < segs[i]["end_sec"] - 1e-6:
                ov += 1
        if ov > 0:
            overlap_vids += 1
            overlap_pairs += ov
        if nm > 0:
            nonmono_vids += 1

    # Check how many predictions are strictly 1..10 monotonic vs contain repeat/skip
    strict_inc_vids = 0
    has_pred_repeat_vids = 0
    seg_counts = []
    for v in VIDS:
        pids = [s["phase_id"] for s in recs[v]["segments"]]
        seg_counts.append(len(pids))
        if all(pids[i] < pids[i + 1] for i in range(len(pids) - 1)):
            strict_inc_vids += 1
        if len(set(pids)) < len(pids):
            has_pred_repeat_vids += 1

    integrity[mname] = {
        "taxonomy": tax,
        "n_videos": len(recs),
        "has_prompt_text_field": f"{has_prompt_txt}/10",
        "has_video_grid_thw_field": f"{has_grid_thw}/10",
        "has_raw_response": f"{has_raw_resp}/10",
        "parse_errors": parse_errs,
        "invalid_segments": inv_segs,
        "clamped_segments": clamped_segs,
        "hit_max_new_tokens": hit_max,
        "duplicate_timestamps": dup_ts,
        "resized_resolutions": res_set,
        "input_tokens_min_max": [min(in_toks), max(in_toks)],
        "output_tokens_min_max": [min(out_toks), max(out_toks)],
        "overlap_vids": overlap_vids,
        "overlap_pairs": overlap_pairs,
        "non_chronological_vids": nonmono_vids,
        "pred_seg_count_min_max": [min(seg_counts), max(seg_counts)],
        "strictly_increasing_phase_vids": f"{strict_inc_vids}/10",
        "vids_with_repeated_pred_phase": f"{has_pred_repeat_vids}/10",
    }

(OUT_DIR / "audit_integrity.json").write_text(json.dumps(integrity, indent=2) + "\n")

# =========================================================================
# 2. 72-FRAME UNIFORM vs 122-FRAME UNIFORM CONFOUND CHECK
# =========================================================================
confound_72_vs_122 = []
for vid in VIDS:
    r122 = u025[vid]
    r72 = u_match_mi[vid]
    fps = VMAP[vid]["fps"]
    nf = VMAP[vid]["n_frames"]
    gt_arr = np.zeros(nf, dtype=np.int32)
    for g in gt_by_vid[vid]:
        gt_arr[g["start_frame"]:g["end_frame"] + 1] = g["phase_id"]
    def quick_acc(rec):
        pr = np.zeros(nf, dtype=np.int32)
        for s in rec["segments"]:
            si = max(0, int(round(s["start_sec"] * fps)))
            ei = min(nf, int(round(s["end_sec"] * fps)))
            if ei > si: pr[si:ei] = s["phase_id"]
        m = gt_arr > 0
        return float((gt_arr[m] == pr[m]).mean())
    confound_72_vs_122.append({
        "video_id": vid, "dur": VMAP[vid]["duration_sec"],
        "same_record": (r122["sampling"]["actual_num_frames"] == r72["sampling"]["actual_num_frames"]),
        "k_122": r122["sampling"]["actual_num_frames"], "k_72": r72["sampling"]["actual_num_frames"],
        "res_122": r122["sampling"]["resized_resolution"], "res_72": r72["sampling"]["resized_resolution"],
        "in_tok_122": r122["input_tokens"], "in_tok_72": r72["input_tokens"],
        "out_tok_122": r122["output_tokens"], "out_tok_72": r72["output_tokens"],
        "uncov_122": r122["uncovered_total_sec"], "uncov_72": r72["uncovered_total_sec"],
        "acc_122": round(quick_acc(r122), 4), "acc_72": round(quick_acc(r72), 4),
    })
(OUT_DIR / "confound_72_vs_122.json").write_text(json.dumps(confound_72_vs_122, indent=2) + "\n")

# =========================================================================
# 3. PER-INSTANCE AUDIT TABLE (12 methods x 117 GT instances = 1,404 rows)
#    Left-closed right-open [start_sec, end_sec), strict 1-to-1 same-class IoU
# =========================================================================
def match_1to1_same_class(pred_segs, gt_segs):
    """Greedy 1-to-1 same-class IoU matching (highest IoU pair first)."""
    pairs = []
    for gi, g in enumerate(gt_segs):
        for pi, p in enumerate(pred_segs):
            if p["phase_id"] != g["phase_id"]:
                continue
            inter = max(0.0, min(p["end_sec"], g["end_sec"]) - max(p["start_sec"], g["start_sec"]))
            union = max(p["end_sec"], g["end_sec"]) - min(p["start_sec"], g["start_sec"])
            iou = inter / union if union > 0 else 0.0
            if iou > 0:
                pairs.append((iou, gi, pi))
    pairs.sort(key=lambda x: -x[0])
    matched_g, matched_p = {}, set()
    for iou, gi, pi in pairs:
        if gi not in matched_g and pi not in matched_p:
            matched_g[gi] = (pi, iou)
            matched_p.add(pi)
    return matched_g

def dur_bucket(d: float) -> str:
    if d < 10.0: return "<10s"
    if d < 20.0: return "10-20s"
    if d < 45.0: return "20-45s"
    if d < 100.0: return "45-100s"
    return ">=100s"

instance_rows = []
for mname, tax, recs in METHODS:
    for vid in VIDS:
        rec = recs[vid]
        fps = VMAP[vid]["fps"]
        nf = VMAP[vid]["n_frames"]
        sel_ts = sorted(set(float(t) for t in rec["sampling"]["frame_timestamps_sec"]))
        cand_ts = sorted(set(float(t) for t in pool_1fps[vid]["frame_timestamps_sec"]))
        pred_segs = rec["segments"]

        # Build frame-level prediction array & detect overlap frames
        pr_arr = np.zeros(nf, dtype=np.int32)
        pr_cov_cnt = np.zeros(nf, dtype=np.int32)
        for s in pred_segs:
            si = max(0, int(round(s["start_sec"] * fps)))
            ei = min(nf, int(round(s["end_sec"] * fps)))
            if ei > si:
                pr_arr[si:ei] = s["phase_id"]
                pr_cov_cnt[si:ei] += 1

        matched_g = match_1to1_same_class(pred_segs, gt_by_vid[vid])

        for g in gt_by_vid[vid]:
            gi = g["gt_idx"]
            gs, ge = g["start_sec"], g["end_sec"]
            gdur = g["dur_sec"]
            pid = g["phase_id"]

            # Left-closed, right-open [gs, ge)
            cand_in = [t for t in cand_ts if gs <= t < ge]
            sel_in = [t for t in sel_ts if gs <= t < ge]
            n_cand = len(cand_in)
            n_sel = len(sel_in)
            sel_span = (max(sel_in) - min(sel_in)) if n_sel >= 2 else 0.0
            rel_min = round((min(sel_in) - gs) / gdur, 3) if n_sel >= 1 else None
            rel_max = round((max(sel_in) - gs) / gdur, 3) if n_sel >= 1 else None

            # Nearest selected frame before/after start & end boundaries
            prev_s = [gs - t for t in sel_ts if t <= gs]
            next_s = [t - gs for t in sel_ts if t >= gs]
            prev_e = [ge - t for t in sel_ts if t <= ge]
            next_e = [t - ge for t in sel_ts if t >= ge]
            b_start_prev = round(min(prev_s), 2) if prev_s else None
            b_start_next = round(min(next_s), 2) if next_s else None
            b_end_prev = round(min(prev_e), 2) if prev_e else None
            b_end_next = round(min(next_e), 2) if next_e else None

            # Frame-level predictions inside GT segment
            seg_pr = pr_arr[g["start_frame"]:g["end_frame"] + 1]
            seg_ov = pr_cov_cnt[g["start_frame"]:g["end_frame"] + 1]
            n_gt_f = len(seg_pr)
            seg_acc = float((seg_pr == pid).mean())
            uncov_frac = float((seg_pr == 0).mean())
            overlap_err_frames = int((seg_ov > 1).sum())
            vals, cnts = np.unique(seg_pr, return_counts=True)
            dom_cls = int(vals[int(np.argmax(cnts))])
            dom_frac = float(cnts.max() / n_gt_f)

            # 1-to-1 same-class match
            if gi in matched_g:
                pi, iou = matched_g[gi]
                mp = pred_segs[pi]
                mp_cls, mp_s, mp_e = mp["phase_id"], mp["start_sec"], mp["end_sec"]
            else:
                pi, iou = -1, 0.0
                mp_cls, mp_s, mp_e = None, None, None

            # Failure category (clean, mutually exclusive)
            if iou >= 0.50:
                cat = "success_iou50"
            elif iou >= 0.25:
                cat = "boundary_shift_iou25_50"
            elif n_sel == 0:
                cat = "uncovered_0frm_missed"
            elif iou > 0.0 or dom_cls == pid:
                cat = "covered_boundary_shift_lt25"
            elif uncov_frac >= 0.5:
                cat = "covered_pred_gap"
            else:
                cat = "covered_wrong_class"

            # Check if repeated instance had >1 predicted same-class segments in the video
            n_pred_same_cls_in_vid = sum(1 for s in pred_segs if s["phase_id"] == pid)
            repeat_status = "na"
            if g["is_repeated"]:
                if iou >= 0.25:
                    repeat_status = "repeat_matched_iou25"
                elif n_sel == 0:
                    repeat_status = "repeat_0frm_blind"
                elif n_pred_same_cls_in_vid <= 1:
                    repeat_status = "repeat_collapsed_single_occ"
                else:
                    repeat_status = "repeat_wrong_time_or_cls"

            instance_rows.append({
                "method": mname, "taxonomy": tax, "video_id": vid, "gt_idx": gi,
                "phase_id": pid, "phase_name": PHASE_NAMES[pid],
                "gt_start_sec": round(gs, 2), "gt_end_sec": round(ge, 2), "gt_dur_sec": round(gdur, 2),
                "dur_bucket": dur_bucket(gdur),
                "occ_num": g["occ_num"], "is_repeated": g["is_repeated"],
                "cand_frames_in_gt": n_cand, "sel_unique_frames_in_gt": n_sel,
                "sel_time_span_in_gt": round(sel_span, 2),
                "sel_rel_min": rel_min, "sel_rel_max": rel_max,
                "b_start_prev_s": b_start_prev, "b_start_next_s": b_start_next,
                "b_end_prev_s": b_end_prev, "b_end_next_s": b_end_next,
                "matched_pred_cls": mp_cls, "matched_pred_start": mp_s, "matched_pred_end": mp_e,
                "matched_same_cls_iou": round(iou, 4),
                "dom_pred_cls": dom_cls, "dom_pred_frac": round(dom_frac, 4),
                "seg_frame_acc": round(seg_acc, 4), "seg_uncov_frac": round(uncov_frac, 4),
                "overlap_err_frames": overlap_err_frames,
                "failure_category": cat, "repeat_status": repeat_status,
            })

csv_path = OUT_DIR / "instance_audit_32b_val10.csv"
with csv_path.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(instance_rows[0].keys()))
    w.writeheader()
    w.writerows(instance_rows)

# =========================================================================
# 4. STRATIFIED SUMMARIES (Duration, Class, First vs Repeat controlled, Video)
# =========================================================================
by_m = defaultdict(list)
for r in instance_rows:
    by_m[r["method"]].append(r)

strat_summary = {}
for mname, _, _ in METHODS:
    rows = by_m[mname]
    cat_cnt = Counter(r["failure_category"] for r in rows)
    rep_cnt = Counter(r["repeat_status"] for r in rows if r["is_repeated"])

    def agg(sub):
        n = len(sub)
        if n == 0: return {}
        n0 = sum(1 for r in sub if r["sel_unique_frames_in_gt"] == 0)
        m25 = sum(1 for r in sub if r["matched_same_cls_iou"] >= 0.25)
        m50 = sum(1 for r in sub if r["matched_same_cls_iou"] >= 0.50)
        mean_acc = sum(r["seg_frame_acc"] for r in sub) / n
        return {
            "n": n, "zero_frm": f"{n0}/{n}", "match25": f"{m25}/{n}",
            "match50": f"{m50}/{n}", "mean_seg_acc": round(mean_acc, 4),
        }

    by_dur = {b: agg([r for r in rows if r["dur_bucket"] == b]) for b in ["<10s", "10-20s", "20-45s", "45-100s", ">=100s"]}
    by_cls = {f"P{c}": agg([r for r in rows if r["phase_id"] == c]) for c in range(1, 11)}
    by_rep = {
        "first_all": agg([r for r in rows if not r["is_repeated"]]),
        "repeat_all": agg([r for r in rows if r["is_repeated"]]),
        # Controlled within same class (P2, P6, P7 — the only classes that repeat in val10)
        "P2_first": agg([r for r in rows if r["phase_id"] == 2 and not r["is_repeated"]]),
        "P2_repeat": agg([r for r in rows if r["phase_id"] == 2 and r["is_repeated"]]),
        "P6_first": agg([r for r in rows if r["phase_id"] == 6 and not r["is_repeated"]]),
        "P6_repeat": agg([r for r in rows if r["phase_id"] == 6 and r["is_repeated"]]),
        "P7_first": agg([r for r in rows if r["phase_id"] == 7 and not r["is_repeated"]]),
        "P7_repeat": agg([r for r in rows if r["phase_id"] == 7 and r["is_repeated"]]),
    }
    by_vid = {str(vid): agg([r for r in rows if r["video_id"] == vid]) for vid in VIDS}
    strat_summary[mname] = {
        "failure_categories": dict(cat_cnt),
        "repeat_statuses": dict(rep_cnt),
        "by_duration": by_dur,
        "by_class": by_cls,
        "by_first_vs_repeat": by_rep,
        "by_video": by_vid,
    }

(OUT_DIR / "stratified_audit_summary.json").write_text(json.dumps(strat_summary, indent=2) + "\n")

# =========================================================================
# 5. CACHED SCORE / FEATURE ATTRIBUTION (READ-ONLY FROM DISK, NO MODEL RUN)
# =========================================================================
feat_attr = {"blip_itm_by_phase": {}, "blip_itm_missed_vs_covered": {}, "dinov2_similarity": {}, "missing_internal_scores": []}
feat_attr["missing_internal_scores"] = [
    "dafs_upstream: per-frame layer-14 attention scores were not saved in selections_dafs_upstream.json (cannot attribute missed segments directly to attention values without re-running Qwen3-VL-2B).",
    "focus_blip_hf: per-arm bandit selection probabilities and coarse/fine trace were not saved in selections_focus_blip_hf.json (only final selected indices and total scored count were saved; however cached full-pool blip_itm_scores.npy from QCA allows checking whether FOCUS-missed segments have lower BLIP ITM scores).",
    "ktv_stage1: KMeans cluster assignments were not saved in video_*.json (only final centroid-nearest indices; cached dinov2.npy allows checking inter-class vs intra-class cosine similarity).",
    "medr_reimpl: per-frame visual/motion event lists were not saved (only event counts n_visual_events/n_motion_events).",
]

# 5a. Analyze cached BLIP ITM scores across phases and missed vs covered segments
phase_itm = defaultdict(list)
for vid in VIDS:
    itm_p = VAL_DIR / "bench_8gpu_32b_selectors/feature_cache" / f"vid_{vid}" / "blip/blip_itm_scores.npy"
    if not itm_p.exists():
        continue
    itm = np.load(itm_p)
    ts = pool_1fps[vid]["frame_timestamps_sec"]
    for g in gt_by_vid[vid]:
        vals = [float(itm[i]) for i, t in enumerate(ts) if g["start_sec"] <= t < g["end_sec"] and i < len(itm)]
        if vals:
            phase_itm[g["phase_id"]].extend(vals)
for c in range(1, 11):
    arr = np.asarray(phase_itm[c])
    feat_attr["blip_itm_by_phase"][f"P{c}_{PHASE_NAMES[c]}"] = {
        "n_frames": int(len(arr)), "mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4),
    }

for mname in ("focus_blip_hf", "blip_topk_hf", "qca_hf_blip"):
    missed_scores, covered_scores = [], []
    for r in by_m[mname]:
        vid = r["video_id"]
        itm = np.load(VAL_DIR / "bench_8gpu_32b_selectors/feature_cache" / f"vid_{vid}" / "blip/blip_itm_scores.npy")
        ts = pool_1fps[vid]["frame_timestamps_sec"]
        vals = [float(itm[i]) for i, t in enumerate(ts) if r["gt_start_sec"] <= t < r["gt_end_sec"] and i < len(itm)]
        if not vals: continue
        if r["sel_unique_frames_in_gt"] == 0:
            missed_scores.append(float(np.mean(vals)))
        else:
            covered_scores.append(float(np.mean(vals)))
    feat_attr["blip_itm_missed_vs_covered"][mname] = {
        "n_missed": len(missed_scores), "missed_mean_itm": round(float(np.mean(missed_scores)), 4) if missed_scores else None,
        "n_covered": len(covered_scores), "covered_mean_itm": round(float(np.mean(covered_scores)), 4) if covered_scores else None,
    }

# 5b. Analyze cached DINOv2 embeddings: within-phase vs cross-phase & first-vs-repeat cosine similarity
dino_within, dino_cross_adj, dino_p2_rep, dino_p6_p7, dino_p6_p9 = [], [], [], [], []
for vid in VIDS:
    dp = VAL_DIR / "bench_8gpu_32b_selectors/feature_cache" / f"vid_{vid}" / "dinov2.npy"
    if not dp.exists(): continue
    emb = np.load(dp)
    ts = pool_1fps[vid]["frame_timestamps_sec"]
    seg_means = []
    for g in gt_by_vid[vid]:
        idxs = [i for i, t in enumerate(ts) if g["start_sec"] <= t < g["end_sec"] and i < len(emb)]
        if not idxs:
            seg_means.append((g, None))
            continue
        sub = emb[idxs]
        mvec = sub.mean(axis=0)
        mvec = mvec / (np.linalg.norm(mvec) + 1e-8)
        seg_means.append((g, mvec))
        if len(sub) >= 2:
            dino_within.append(float((sub @ mvec).mean()))
    for i in range(len(seg_means) - 1):
        g1, v1 = seg_means[i]
        g2, v2 = seg_means[i + 1]
        if v1 is not None and v2 is not None:
            dino_cross_adj.append(float(v1 @ v2))
    # Specific pairs
    p2s = [v for g, v in seg_means if g["phase_id"] == 2 and v is not None]
    if len(p2s) >= 2:
        dino_p2_rep.append(float(p2s[0] @ p2s[1]))
    p6s = [v for g, v in seg_means if g["phase_id"] == 6 and v is not None]
    p7s = [v for g, v in seg_means if g["phase_id"] == 7 and v is not None]
    p9s = [v for g, v in seg_means if g["phase_id"] == 9 and v is not None]
    if p6s and p7s: dino_p6_p7.append(float(p6s[0] @ p7s[0]))
    if p6s and p9s: dino_p6_p9.append(float(p6s[0] @ p9s[0]))

feat_attr["dinov2_similarity"] = {
    "within_segment_mean_cos": round(float(np.mean(dino_within)), 4),
    "adjacent_diff_phase_mean_cos": round(float(np.mean(dino_cross_adj)), 4),
    "P2_first_vs_repeat_cos": round(float(np.mean(dino_p2_rep)), 4),
    "P6_vs_P7_cos": round(float(np.mean(dino_p6_p7)), 4),
    "P6_vs_P9_cos": round(float(np.mean(dino_p6_p9)), 4),
}
(OUT_DIR / "feature_attribution_audit.json").write_text(json.dumps(feat_attr, indent=2) + "\n")

# =========================================================================
# 6. CROSS-METHOD AGREEMENT & COMPLEMENTARY SUCCESS
# =========================================================================
budget_methods = ["uniform_0.25", "ktv_stage1", "maxinfo_fast", "uniform_match_maxinfo",
                  "medr_reimpl", "surg_adaptive", "qca_hf_blip", "dafs_upstream", "focus_blip_hf", "blip_topk_hf"]
inst_keys = [(r["video_id"], r["gt_idx"]) for r in by_m["uniform_0.25"]]
common_fail_25, common_ok_25, comp_cases = [], [], []
for vid, gi in inst_keys:
    m_map = {m: next(r for r in by_m[m] if r["video_id"] == vid and r["gt_idx"] == gi) for m in budget_methods}
    ok_ms = [m for m in budget_methods if m_map[m]["matched_same_cls_iou"] >= 0.25]
    ref_r = m_map["uniform_0.25"]
    entry = {
        "video_id": vid, "gt_idx": gi, "phase_id": ref_r["phase_id"], "phase_name": ref_r["phase_name"],
        "gt_dur_sec": ref_r["gt_dur_sec"], "is_repeated": ref_r["is_repeated"],
        "n_ok_of_10": len(ok_ms), "ok_methods": ok_ms,
    }
    if len(ok_ms) == 0:
        common_fail_25.append(entry)
    elif len(ok_ms) == len(budget_methods):
        common_ok_25.append(entry)
    else:
        comp_cases.append(entry)

cross_summary = {
    "n_total_gt_instances": len(inst_keys),
    "all_10_methods_fail_iou25": len(common_fail_25),
    "all_10_methods_succeed_iou25": len(common_ok_25),
    "complementary_mixed_iou25": len(comp_cases),
    "all_fail_by_phase": dict(Counter(e["phase_id"] for e in common_fail_25)),
    "all_fail_repeat_count": sum(1 for e in common_fail_25 if e["is_repeated"]),
    "all_fail_short_lt15s": sum(1 for e in common_fail_25 if e["gt_dur_sec"] < 15.0),
    "sample_all_fail": common_fail_25[:10],
    "sample_complementary": sorted(comp_cases, key=lambda x: abs(x["n_ok_of_10"] - 5))[:10],
}
(OUT_DIR / "cross_method_audit.json").write_text(json.dumps(cross_summary, indent=2) + "\n")

# =========================================================================
# 7. VISUALIZATION 1: TIMELINE ALIGNMENT PLOTS (ALL 10 VAL VIDEOS)
# =========================================================================
PLOT_METHODS = [
    ("uniform_1.0", "1.0fps ref"),
    ("uniform_0.25", "unif 0.25"),
    ("uniform_match_maxinfo", "unif@72"),
    ("ktv_stage1", "KTV-S1"),
    ("maxinfo_fast", "MaxInfo"),
    ("medr_reimpl", "MEDR"),
    ("surg_adaptive", "SurgAdp"),
    ("qca_hf_blip", "QCA"),
    ("dafs_upstream", "DAFS"),
    ("focus_blip_hf", "FOCUS"),
]
m_lookup = {m: recs for m, _, recs in METHODS}

def draw_timeline_group(vids_subset, out_png, title):
    fig, axes = plt.subplots(len(vids_subset), 1, figsize=(16, 4.2 * len(vids_subset)), squeeze=False)
    for ax_i, vid in enumerate(vids_subset):
        ax = axes[ax_i, 0]
        dur = VMAP[vid]["duration_sec"]
        y_labels = ["GT"]
        # Row 0 (top): GT
        y_top = len(PLOT_METHODS) * 2
        for g in gt_by_vid[vid]:
            ax.barh(y_top, g["dur_sec"], left=g["start_sec"], height=0.8,
                    color=PHASE_COLORS[g["phase_id"]], edgecolor="black", linewidth=0.5)
            if g["dur_sec"] >= dur * 0.03:
                ax.text(g["start_sec"] + g["dur_sec"]/2, y_top, f"P{g['phase_id']}",
                        ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
        yticks = [y_top]
        for mi, (mkey, mshort) in enumerate(PLOT_METHODS):
            rec = m_lookup[mkey][vid]
            y_pred = (len(PLOT_METHODS) - 1 - mi) * 2
            y_sel = y_pred + 0.72
            # Selected frame ticks
            ts = rec["sampling"]["frame_timestamps_sec"]
            ax.vlines(ts, y_sel - 0.18, y_sel + 0.18, color="#222222", linewidth=0.45, alpha=0.8)
            # Predicted segments
            for s in rec["segments"]:
                ax.barh(y_pred, s["end_sec"] - s["start_sec"], left=s["start_sec"], height=0.58,
                        color=PHASE_COLORS[s["phase_id"]], edgecolor="black", linewidth=0.35, alpha=0.9)
            yticks.append(y_pred + 0.25)
            y_labels.append(f"{mshort} (K={rec['sampling']['actual_num_frames']})")
        ax.set_yticks(yticks)
        ax.set_yticklabels(y_labels, fontsize=8)
        ax.set_xlim(0, dur)
        ax.set_xlabel("Time (seconds)", fontsize=8)
        ax.set_title(f"Video {vid} (dur={dur:.1f}s, surgeon={VMAP[vid]['surgeon']}, GT segs={len(gt_by_vid[vid])})", fontsize=10, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.4)
    handles = [mpatches.Patch(color=PHASE_COLORS[c], label=f"P{c}: {PHASE_NAMES[c]}") for c in range(1, 11)]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=8, frameon=True)
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

draw_timeline_group(VIDS[:5], FIG_DIR / "timeline_val10_part1_short5.png", "Val10 Whole-Video 32B v2 Alignment: GT vs Selected Ticks vs Predictions (Videos 350, 846, 847, 896, 883)")
draw_timeline_group(VIDS[5:], FIG_DIR / "timeline_val10_part2_long5.png", "Val10 Whole-Video 32B v2 Alignment: GT vs Selected Ticks vs Predictions (Videos 810, 295, 288, 856, 921)")

# =========================================================================
# 8. VISUALIZATION 2: REPRESENTATIVE FAILURE & CONTROL FRAME STRIPS
#    Strictly from existing exported_1fps_jpegs/vid_*/
# =========================================================================
def make_frame_strip(cases, out_jpg, title):
    """cases: list of (row_label, vid, [t_sec_1, t_sec_2, ...])"""
    tw, th = 224, 168
    max_cols = max(len(c[2]) for c in cases)
    sheet = Image.new("RGB", (max_cols * tw + 10, 40 + len(cases) * (th + 46)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 10), title, fill="black")
    for r_idx, (label, vid, target_ts) in enumerate(cases):
        top = 40 + r_idx * (th + 46)
        draw.text((8, top), label, fill="black")
        vdir = VAL_DIR / "exported_1fps_jpegs" / f"vid_{vid}"
        ts_arr = np.asarray(pool_1fps[vid]["frame_timestamps_sec"])
        for c_idx, t_req in enumerate(target_ts):
            x, y = c_idx * tw + 4, top + 18
            if t_req is None:
                continue
            nearest_i = int(np.argmin(np.abs(ts_arr - t_req)))
            jpg = vdir / f"{nearest_i:04d}.jpg"
            if jpg.exists():
                im = Image.open(jpg).convert("RGB")
                im.thumbnail((tw - 6, th - 6))
                sheet.paste(im, (x, y))
                draw.text((x + 2, top + th + 16), f"req={t_req:.1f}s img={ts_arr[nearest_i]:.1f}s", fill="black")
            else:
                draw.text((x + 4, y + 40), f"MISSING {jpg.name}", fill="red")
    sheet.save(out_jpg, quality=90)

# Build 2 visual inspection sheets:
# Sheet A: Repeated short P2 (viscous injection) & P6<->P7 alternation (vid=810, vid=847) + FOCUS blind spot (vid=350)
make_frame_strip([
    ("vid=810 P2 repeat [328.5-342.9s] (0/10 methods detect@25): pre, start, mid, end, post", 810, [324.0, 329.0, 335.0, 342.0, 347.0]),
    ("vid=810 P6->P7->P6->P7 [243-328s] (cross-phase visual similarity): P6(235s), P7(255s), P6(280s), P7(310s), P2(335s)", 810, [235.0, 255.0, 280.0, 310.0, 335.0]),
    ("vid=350 FOCUS 0-frame blind tail [147-248.8s]: P6(150s), P7(162s), P2_rep(170s), P8(183s), P10(238s)", 350, [150.0, 162.0, 170.0, 183.0, 238.0]),
    ("vid=847 P5 Phaco success control [63.1-122.0s] (10/10 methods match): pre, start, mid, end, post", 847, [59.0, 65.0, 92.0, 120.0, 126.0]),
], FIG_DIR / "case_frames_failure_vs_control_A.jpg", "Visual Audit Sheet A: Repeated Short Phase (P2), Cross-Class Similarity (P6/P7), FOCUS Blind Tail, and Success Control (P5)")

# Sheet B: Long video vid=856 & vid=921 (why uniform_0.25 collapsed Acc=0.055 while uniform@72 got much higher!)
make_frame_strip([
    ("vid=856 long P1 [5.4-120.8s] & P2 [120.8-137.6s]: 15s, 60s, 115s, 128s, 150s(P3)", 856, [15.0, 60.0, 115.0, 128.0, 150.0]),
    ("vid=856 P5 [325-496.6s] & P6/P7/P2/P8 tail: 350s(P5), 520s(P6), 620s(P6), 738s(P2_rep), 755s(P8)", 856, [350.0, 520.0, 620.0, 738.0, 755.0]),
    ("vid=921 long early phases P1-P4 [11.6-323.1s]: 40s(P1), 110s(P2), 180s(P3), 270s(P4), 420s(P5)", 921, [40.0, 110.0, 180.0, 270.0, 420.0]),
    ("vid=288 long video success control (Acc=0.78 on unif025): 25s(P1), 85s(P3), 250s(P5), 400s(P6), 540s(P8)", 288, [25.0, 85.0, 250.0, 400.0, 540.0]),
], FIG_DIR / "case_frames_long_videos_B.jpg", "Visual Audit Sheet B: Long Videos (856, 921) with Extended Early Phases vs Long Success Control (288)")

# =========================================================================
# 9. PRINT CONCISE KEY FACTS TO STDOUT FOR IMMEDIATE VERIFICATION
# =========================================================================
print("=== 1. INTEGRITY HIGHLIGHTS ===")
for m, d in integrity.items():
    print(f"  {m:22s} | prompt_fld={d['has_prompt_text_field']} grid={d['has_video_grid_thw_field']} parse_err={d['parse_errors']} inv={d['invalid_segments']} ov_vids={d['overlap_vids']} strict_inc={d['strictly_increasing_phase_vids']} rep_pred_vids={d['vids_with_repeated_pred_phase']} tok={d['input_tokens_min_max']}")

print("\n=== 2. 72-FRAME vs 122-FRAME UNIFORM CONFOUND CHECK ===")
for r in confound_72_vs_122:
    if not r["same_record"]:
        print(f"  vid={r['video_id']} dur={r['dur']:5.1f}s | K:{r['k_122']}->{r['k_72']} res:{r['res_122']}->{r['res_72']} tok:{r['in_tok_122']}->{r['in_tok_72']} uncov:{r['uncov_122']}->{r['uncov_72']} | Acc:{r['acc_122']:.3f}->{r['acc_72']:.3f} (d={r['acc_72']-r['acc_122']:+.3f})")

print("\n=== 3. FAILURE TAXONOMY COUNTS (out of 117 GT instances) ===")
for m, _, _ in METHODS:
    c = strat_summary[m]["failure_categories"]
    print(f"  {m:22s} | ok50={c.get('success_iou50',0):2d} shift25_50={c.get('boundary_shift_iou25_50',0):2d} | 0frm={c.get('uncovered_0frm_missed',0):2d} wrong_cls={c.get('covered_wrong_class',0):2d} shift_lt25={c.get('covered_boundary_shift_lt25',0):2d} pred_gap={c.get('covered_pred_gap',0):2d}")

print("\n=== 4. DURATION & CONTROLLED FIRST-vs-REPEAT (selected representative methods) ===")
for m in ["uniform_1.0", "uniform_0.25", "ktv_stage1", "maxinfo_fast", "uniform_match_maxinfo", "medr_reimpl", "qca_hf_blip", "focus_blip_hf"]:
    bd = strat_summary[m]["by_duration"]
    br = strat_summary[m]["by_first_vs_repeat"]
    dstr = " | ".join(f"{b}:{bd[b]['match25']}(0f={bd[b]['zero_frm']})" for b in ["<10s", "10-20s", "20-45s", "45-100s", ">=100s"])
    print(f"  {m:22s} DUR  : {dstr}")
    print(f"  {m:22s} REP  : first={br['first_all']['match25']} rep={br['repeat_all']['match25']} | P2:1st={br['P2_first']['match25']} rep={br['P2_repeat']['match25']} | P6:1st={br['P6_first']['match25']} rep={br['P6_repeat']['match25']} | P7:1st={br['P7_first']['match25']} rep={br['P7_repeat']['match25']}")

print("\n=== 5. FEATURE / SCORE ATTRIBUTION ===")
print("  BLIP ITM missed vs covered:", json.dumps(feat_attr["blip_itm_missed_vs_covered"]))
print("  BLIP ITM by phase (mean):", {k: v["mean"] for k, v in feat_attr["blip_itm_by_phase"].items()})
print("  DINOv2 cosine sims:", json.dumps(feat_attr["dinov2_similarity"]))

print("\n=== 6. CROSS-METHOD AGREEMENT ===")
print(f"  Total GT instances={cross_summary['n_total_gt_instances']} | all_10_fail@25={cross_summary['all_10_methods_fail_iou25']} | all_10_ok@25={cross_summary['all_10_methods_succeed_iou25']} | mixed={cross_summary['complementary_mixed_iou25']}")
print(f"  All-10-fail by phase: {cross_summary['all_fail_by_phase']} | repeat={cross_summary['all_fail_repeat_count']}/17 | short(<15s)={cross_summary['all_fail_short_lt15s']}")
print("AUDIT_COMPLETE")
