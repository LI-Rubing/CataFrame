#!/usr/bin/env python3
"""Implementations of the 4 new training-free keyframe selectors on val10 1 fps pool:
  1. ktv_stage1    (Query-agnostic, official KTV commit d77f844a, Stage 1 DINOv2 KMeans only)
  2. maxinfo_fast  (Query-agnostic, official MaxInfo commit 82b1f553, CLIP-L/14-336 + SVD + rect_maxvol)
  3. qca_hf_blip   (Query-aware, official QCA commit 2c7a46d4, BLIP-ITM HF adaptation + 16-seg quota + FPS)
  4. medr_reimpl   (Query-agnostic event-driven, arXiv:2608.15058v2 paper reimplementation, no official repo)

No GT labels are ever read or passed to any selector.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.special import softmax
from sklearn.cluster import KMeans

CLIP_PATH = "@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212/hope_clip/clip-vit-large-patch14-336"
DINO_NAME = "facebook/dinov2-small"
DINO_REV = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
BLIP_NAME = "Salesforce/blip-itm-large-coco"
BLIP_REV = "19502f1e215844f7e48bd48473f86932486d3441"

METHOD_PROVENANCE = {
    "ktv_stage1": {
        "taxonomy": "query-agnostic (per arXiv:2610.36327v1)",
        "paper": "KTV: Keyframes and Key Tokens Selection for Efficient Training-Free Video LLMs (AAAI 2026)",
        "repo": "https://github.com/hktk07/KTV",
        "commit": "d77f844a9214d8c66cc60d33395efd89273928ee",
        "params": {"n_clusters": "K (0.25fps budget)", "init": "k-means++", "n_init": 10, "random_state": 0, "encoder": "facebook/dinov2-small@ed25f3a3"},
        "differences": "Stage 1 DINOv2 KMeans clustering only (closest frame to each centroid, chronological order); explicitly excludes Stage 2 CLIP text-ordering and LLaVA visual token pruning.",
    },
    "maxinfo_fast": {
        "taxonomy": "query-agnostic (per arXiv:2610.36327v1)",
        "paper": "MaxInfo: A Training-Free Key-Frame Selection Method Using Maximum Volume for Enhanced Video Understanding (arXiv:2502.03183)",
        "repo": "https://github.com/FusionBrainLab/MaxInfo",
        "commit": "82b1f553a21654cff660bccd090588a87b697be9",
        "params": {"version": "Fast (1fps)", "encoder": "openai/clip-vit-large-patch14-336", "svd_r": 8, "tol": 0.30, "maxK": "K (0.25fps budget)"},
        "differences": "Uses official Code-Submit-Qwen2-VL-Fast-Version.ipynb pipeline (CLIP-L/14-336 get_image_features -> SVD u[:, :8] -> maxvolpy.maxvol.rect_maxvol(tol=0.30, maxK=K)); preserves actual returned count without silent padding if < K.",
    },
    "qca_hf_blip": {
        "taxonomy": "query-aware (per arXiv:2610.36327v1)",
        "paper": "QCA: Query-Aware Keyframe Selection (official repo hktk07/QCA)",
        "repo": "https://github.com/hktk07/QCA",
        "commit": "2c7a46d4df767a9d2c1e658d57e9d0933c30cae4",
        "params": {"num_segments": 16, "beta": 0.5, "gamma": 0.5, "softmax_tau": 1.0, "var_T": 0.5, "scorer": "HF Salesforce/blip-itm-large-coco@19502f1e"},
        "differences": "Exact official keyframes_select.py algorithm (segment variance + ITM softmax fusion, quota allocation & redistribution, adaptive gamma threshold + GPU farthest-point sampling); uses HF BLIP-ITM-large-coco (mean over 10 phase descriptions) instead of LAVIS BLIP.",
    },
    "medr_reimpl": {
        "taxonomy": "query-agnostic event-driven (per arXiv:2610.36327v1)",
        "paper": "MEDR: Query-Independent Frame Selection via Multi-Signal Event Modeling and Dynamic Rescoring (arXiv:2608.15058v2)",
        "repo": "None (no official GitHub repo in arXiv:2608.15058v2; strict paper reimplementation)",
        "commit": "paper_reimplementation_v1",
        "params": {"rho": 0.85, "max_candidates_M": 512, "channels": "Visual(hist+SSIM+pHash) + Motion(Farneback optical flow); OCR omitted (no subtitles/text in Cataract-101)"},
        "differences": "Paper reimplementation of Section 3 (Eq. 1-18). Text/OCR channel has zero support on cataract surgical video and is omitted per Eq. 7 (|K|=2 active channels).",
    },
}


# ---------------------------------------------------------------------------
# Shared lightweight feature extractors (cached to disk per video)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def get_dinov2_features(frames_rgb: list[np.ndarray], cache_path: Path, device: str = "cuda:0") -> np.ndarray:
    if cache_path.exists():
        return np.load(cache_path, allow_pickle=False)
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(DINO_NAME, revision=DINO_REV)
    model = AutoModel.from_pretrained(DINO_NAME, revision=DINO_REV).to(device=device, dtype=torch.float16).eval()
    vecs = []
    for s in range(0, len(frames_rgb), 32):
        imgs = [Image.fromarray(f) for f in frames_rgb[s:s+32]]
        inp = proc(images=imgs, return_tensors="pt").to(device=device, dtype=torch.float16)
        emb = model(**inp).last_hidden_state[:, 0].float()
        emb = torch.nn.functional.normalize(emb, dim=-1)
        vecs.append(emb.cpu().numpy())
    arr = np.concatenate(vecs, axis=0).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npy")
    np.save(tmp, arr, allow_pickle=False)
    tmp.replace(cache_path)
    del proc, model
    torch.cuda.empty_cache()
    return arr


@torch.inference_mode()
def get_clip_features(frames_rgb: list[np.ndarray], cache_path: Path, device: str = "cuda:0") -> np.ndarray:
    if cache_path.exists():
        return np.load(cache_path, allow_pickle=False)
    from transformers import CLIPModel, CLIPProcessor
    proc = CLIPProcessor.from_pretrained(CLIP_PATH)
    model = CLIPModel.from_pretrained(CLIP_PATH).to(device=device, dtype=torch.float16).eval()
    vecs = []
    for s in range(0, len(frames_rgb), 32):
        imgs = [Image.fromarray(f) for f in frames_rgb[s:s+32]]
        inp = proc(images=imgs, return_tensors="pt").to(device=device)
        out = model.get_image_features(**inp)
        if not isinstance(out, torch.Tensor):
            out = getattr(out, "pooler_output", None) if getattr(out, "pooler_output", None) is not None else out[0]
        vecs.append(out.float().cpu().numpy())
    arr = np.concatenate(vecs, axis=0).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npy")
    np.save(tmp, arr, allow_pickle=False)
    tmp.replace(cache_path)
    del proc, model
    torch.cuda.empty_cache()
    return arr


@torch.inference_mode()
def get_blip_feats_and_itm(frames_rgb: list[np.ndarray], queries: list[str], cache_dir: Path, device: str = "cuda:0"):
    f_path = cache_dir / "blip_feats.npy"
    s_path = cache_dir / "blip_itm_scores.npy"
    if f_path.exists() and s_path.exists():
        return np.load(f_path, allow_pickle=False), np.load(s_path, allow_pickle=False)
    from transformers import BlipForImageTextRetrieval, BlipProcessor
    proc = BlipProcessor.from_pretrained(BLIP_NAME, revision=BLIP_REV)
    model = BlipForImageTextRetrieval.from_pretrained(BLIP_NAME, revision=BLIP_REV).to(device).eval()

    # 1. Image embeddings from vision_model CLS token (L2 normalized)
    feats = []
    for s in range(0, len(frames_rgb), 16):
        imgs = [Image.fromarray(f) for f in frames_rgb[s:s+16]]
        inp = proc(images=imgs, return_tensors="pt").to(device)
        vout = model.vision_model(pixel_values=inp["pixel_values"])
        cls = vout.last_hidden_state[:, 0, :].float()
        cls = torch.nn.functional.normalize(cls, dim=-1)
        feats.append(cls.cpu().numpy())
    feats_arr = np.concatenate(feats, axis=0).astype(np.float32)

    # 2. ITM scores averaged equally over all 10 phase descriptions
    per_opt = []
    for text in queries:
        vals = []
        for s in range(0, len(frames_rgb), 16):
            imgs = [Image.fromarray(f) for f in frames_rgb[s:s+16]]
            inp = proc(images=imgs, text=[text]*len(imgs), padding="max_length",
                       truncation=True, max_length=35, return_tensors="pt").to(device)
            out = model(**inp, use_itm_head=True)
            vals.extend(out.itm_score.float().softmax(-1)[:, 1].cpu().tolist())
        per_opt.append(vals)
    itm_arr = np.mean(per_opt, axis=0).astype(np.float32)

    cache_dir.mkdir(parents=True, exist_ok=True)
    tf, ts = f_path.with_suffix(".tmp.npy"), s_path.with_suffix(".tmp.npy")
    np.save(tf, feats_arr, allow_pickle=False)
    np.save(ts, itm_arr, allow_pickle=False)
    tf.replace(f_path)
    ts.replace(s_path)
    del proc, model
    torch.cuda.empty_cache()
    return feats_arr, itm_arr


# ---------------------------------------------------------------------------
# 1. KTV Stage 1 (official cluster_keyframe_and_order.py video_frame_clustering)
# ---------------------------------------------------------------------------
def select_ktv_stage1(frames_rgb: list[np.ndarray], k: int, feat_cache: Path, device: str = "cuda:0") -> tuple[list[int], dict]:
    t0 = time.time()
    feats = get_dinov2_features(frames_rgb, feat_cache, device=device)
    n = len(feats)
    if k >= n:
        return list(range(n)), {"select_sec": round(time.time() - t0, 3), "raw_unique": n}
    kmeans = KMeans(n_clusters=k, random_state=0, init="k-means++", n_init=10).fit(feats)
    centers = kmeans.cluster_centers_
    distances = np.linalg.norm(feats - centers[:, np.newaxis, :], axis=2)
    closest = np.argmin(distances, axis=1)
    selected = sorted(set(int(i) for i in closest))
    return selected, {
        "select_sec": round(time.time() - t0, 3),
        "n_clusters": k,
        "raw_unique_count": len(selected),
    }


# ---------------------------------------------------------------------------
# 2. MaxInfo Fast (official Code-Submit-Qwen2-VL-Fast-Version.ipynb)
# ---------------------------------------------------------------------------
def select_maxinfo_fast(frames_rgb: list[np.ndarray], k: int, feat_cache: Path, device: str = "cuda:0") -> tuple[list[int], dict]:
    from maxvolpy.maxvol import rect_maxvol
    t0 = time.time()
    feats = get_clip_features(frames_rgb, feat_cache, device=device)
    n = len(feats)
    r = min(8, n, k)
    u, _s, _vt = np.linalg.svd(feats, full_matrices=False)
    low_dim = u[:, :r]
    # Official Fast version uses r=8, tol=0.30; cap at maxK=k so it respects budget K
    piv, _C = rect_maxvol(low_dim, tol=0.30, minK=r, maxK=k)
    selected = sorted(set(int(i) for i in piv))
    # Official notebook: drop last frame if odd (for temporal_patch_size=2)
    if len(selected) > 1 and len(selected) % 2 != 0:
        selected = selected[:-1]
    return selected, {
        "select_sec": round(time.time() - t0, 3),
        "svd_r": r,
        "tol": 0.30,
        "maxK": k,
        "raw_piv_count": int(len(piv)),
        "returned_count": len(selected),
    }


# ---------------------------------------------------------------------------
# 3. QCA (official QCA/keyframes_select.py)
# ---------------------------------------------------------------------------
def _qca_segment_variance(feat_array: np.ndarray, num_segments: int = 16, T: float = 0.5):
    n, d = feat_array.shape
    base, extra = divmod(n, num_segments)
    lengths = [base + 1 if i < extra else base for i in range(num_segments)]
    global_mean = feat_array.mean(axis=0)
    mean_diff_sq_list, trace_cov_list = [], []
    start = 0
    for seg_len in lengths:
        seg = feat_array[start:start + seg_len]
        seg_mean = seg.mean(axis=0) if seg_len > 0 else np.zeros(d, dtype=np.float32)
        mean_diff_sq_list.append(float(np.sum((global_mean - seg_mean) ** 2)))
        var_per_dim = np.var(seg, axis=0, ddof=1) if seg_len > 1 else np.zeros(d, dtype=np.float32)
        trace_cov_list.append(float(var_per_dim.sum()))
        start += seg_len
    mean_part = softmax(np.asarray(mean_diff_sq_list, dtype=np.float32) / T)
    trace_part = softmax(np.asarray(trace_cov_list, dtype=np.float32) / T)
    fused_score = mean_part + trace_part
    fused_weight = softmax(fused_score / T)
    return fused_weight.astype(np.float32)


def _qca_allocate_and_redistribute(capacities: np.ndarray, scores: np.ndarray, total_keep: int) -> np.ndarray:
    target_eff = min(int(total_keep), int(capacities.sum()))
    weights = scores.astype(np.float64)
    weights = weights / weights.sum()
    raw = weights * target_eff
    m = np.floor(raw).astype(np.int64)
    rem = target_eff - int(m.sum())
    if rem > 0:
        frac = raw - m
        for idx in np.argsort(-frac, kind="stable"):
            if rem <= 0:
                break
            if m[idx] < capacities[idx]:
                m[idx] += 1
                rem -= 1
    m = np.minimum(np.maximum(m, 0), capacities)
    rem = target_eff - int(m.sum())
    if rem > 0:
        for idx in np.argsort(-scores, kind="stable"):
            if rem <= 0:
                break
            spare = int(capacities[idx] - m[idx])
            if spare > 0:
                add = min(spare, rem)
                m[idx] += add
                rem -= add
    return m


def _qca_fps_gpu(segment_feats_t: torch.Tensor, cand_np: np.ndarray, anchor_local: int, m: int) -> list[int]:
    if m <= 0:
        return []
    device = segment_feats_t.device
    cand = torch.as_tensor(cand_np, device=device, dtype=torch.long)
    if not torch.any(cand == anchor_local):
        cand = torch.unique(torch.cat([cand, torch.tensor([anchor_local], device=device, dtype=torch.long)]))
    C = cand.numel()
    if C <= m:
        return cand[:m].tolist()
    X = segment_feats_t.index_select(0, cand)
    anchor_pos = (cand == anchor_local).nonzero(as_tuple=False).item()
    selected = torch.zeros(C, device=device, dtype=torch.bool)
    selected[anchor_pos] = True
    x2 = (X * X).sum(dim=1)
    a = X[anchor_pos]
    min_dist = x2 + (a * a).sum() - 2.0 * (X @ a)
    min_dist[selected] = -1.0
    for _ in range(m - 1):
        best = torch.argmax(min_dist).item()
        if min_dist[best].item() < 0:
            break
        selected[best] = True
        b = X[best]
        dist_b = x2 + (b * b).sum() - 2.0 * (X @ b)
        min_dist = torch.minimum(min_dist, dist_b)
        min_dist[selected] = -1.0
    return cand[selected].tolist()[:m]


def select_qca_hf_blip(frames_rgb: list[np.ndarray], k: int, queries: list[str], cache_dir: Path, device: str = "cuda:0") -> tuple[list[int], dict]:
    t0 = time.time()
    feats, itm_scores = get_blip_feats_and_itm(frames_rgb, queries, cache_dir, device=device)
    n = len(feats)
    num_segments = 16
    beta, gamma, softmax_tau, var_T = 0.5, 0.5, 1.0, 0.5
    feats_norm = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)

    seg_var_soft = _qca_segment_variance(feats_norm, num_segments=num_segments, T=var_T)
    base, extra = divmod(n, num_segments)
    lengths = [base + 1 if i < extra else base for i in range(num_segments)]
    offsets = np.cumsum([0] + lengths[:-1])
    sim_segs = [itm_scores[offsets[j]:offsets[j] + lengths[j]] for j in range(num_segments)]
    clip_sim = np.asarray([float(np.mean(s)) if len(s) else 0.0 for s in sim_segs], dtype=np.float32)
    soft_sim = softmax(clip_sim / softmax_tau)
    clip_score = beta * seg_var_soft + (1.0 - beta) * soft_sim

    caps = np.asarray(lengths, dtype=np.int64)
    m_per_seg = _qca_allocate_and_redistribute(caps, clip_score, k)
    feats_t = torch.from_numpy(feats_norm).to(device=device, dtype=torch.float16)

    selected = []
    for j in range(num_segments):
        m_j = int(m_per_seg[j])
        L_j = lengths[j]
        if m_j <= 0 or L_j == 0:
            continue
        sim_seg = sim_segs[j]
        anchor = int(np.argmax(sim_seg))
        max_sim = float(sim_seg.max())
        thr = max_sim if max_sim <= 0 else gamma * max_sim
        while True:
            cands = np.where(sim_seg >= thr)[0].astype(np.int32)
            if anchor not in cands:
                cands = np.unique(np.concatenate([np.array([anchor], dtype=np.int32), cands]))
            if len(cands) >= m_j or thr <= 1e-6 or len(cands) == L_j:
                break
            thr *= 0.5
        seg_t = feats_t[offsets[j]:offsets[j] + L_j]
        local_sel = _qca_fps_gpu(seg_t, cands, anchor, min(m_j, len(cands)))
        selected.extend(int(offsets[j] + li) for li in local_sel)

    selected = sorted(set(selected))
    return selected, {
        "select_sec": round(time.time() - t0, 3),
        "m_per_segment": [int(x) for x in m_per_seg],
        "returned_count": len(selected),
    }


# ---------------------------------------------------------------------------
# 4. MEDR (strict paper reimplementation of arXiv:2608.15058v2 Sec 3, Eq. 1-18)
# ---------------------------------------------------------------------------
def _phash_bits(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    med = np.median(dct[1:, 1:])
    return (dct > med).flatten()


def _hsv_hist(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    s = float(h.sum())
    return (h / s) if s > 0 else h


def _ssim_fast(g1: np.ndarray, g2: np.ndarray) -> float:
    a = g1.astype(np.float32)
    b = g2.astype(np.float32)
    mu1, mu2 = a.mean(), b.mean()
    s1, s2 = a.var(), b.var()
    cov = ((a - mu1) * (b - mu2)).mean()
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    num = (2 * mu1 * mu2 + c1) * (2 * cov + c2)
    den = (mu1 ** 2 + mu2 ** 2 + c1) * (s1 + s2 + c2)
    return float(np.clip(num / (den + 1e-8), 0.0, 1.0))


def _rank_norm(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n <= 1:
        return np.zeros_like(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, n)
    return ranks


def select_medr_reimpl(frames_rgb: list[np.ndarray], timestamps: list[float], k: int) -> tuple[list[int], dict]:
    """Strict paper reimplementation of MEDR (arXiv:2608.15058v2, Sec 3.2-3.3)."""
    t0 = time.time()
    T = len(frames_rgb)
    B = min(k, T)
    if B >= T:
        return list(range(T)), {"select_sec": round(time.time() - t0, 3)}

    grays = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames_rgb]
    grays_small = [cv2.resize(g, (128, 96), interpolation=cv2.INTER_AREA) for g in grays]
    hists = np.stack([_hsv_hist(f) for f in frames_rgb], axis=0)
    phashes = np.stack([_phash_bits(g) for g in grays], axis=0)

    # --- Visual change signal d_i (Eq. 4): hist diff + (1 - SSIM) + pHash hamming ---
    d_raw = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        h_diff = 0.5 * float(np.abs(hists[i] - hists[i - 1]).sum())
        ssim_diff = 1.0 - _ssim_fast(grays_small[i], grays_small[i - 1])
        ph_diff = float(np.mean(phashes[i] != phashes[i - 1]))
        d_raw[i] = (h_diff + ssim_diff + ph_diff) / 3.0

    d_norm = _rank_norm(d_raw)
    d_bar = d_norm.copy()
    if T > 2:
        d_bar[1:-1] = 0.25 * d_norm[:-2] + 0.5 * d_norm[1:-1] + 0.25 * d_norm[2:]

    S = np.zeros(T, dtype=np.float64)
    for i in range(T):
        left = d_bar[i] if i > 0 else 0.0
        right = d_bar[i + 1] if i + 1 < T else 0.0
        S[i] = 1.0 - max(left, right)

    # Visual events: split at strong local changes (top peaks > median + 1.0*MAD)
    med_d = float(np.median(d_bar[1:]))
    mad_d = float(np.median(np.abs(d_bar[1:] - med_d))) + 1e-6
    cut_thr = med_d + 1.5 * mad_d
    cuts = [0] + [i for i in range(1, T) if d_bar[i] >= cut_thr] + [T]
    visual_events = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b <= a:
            continue
        rep = a + int(np.argmax(S[a:b]))
        strength = float((b - a) * np.mean(S[a:b]))
        visual_events.append(("visual", a, b - 1, rep, math.log1p(max(strength, 0.0))))

    # --- Motion events (Farneback dense optical flow excess & concentration) ---
    m_raw = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        flow = cv2.calcOpticalFlowFarneback(
            grays_small[i - 1], grays_small[i], None, 0.5, 2, 9, 2, 5, 1.1, 0
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        mean_m = float(mag.mean())
        p90_m = float(np.percentile(mag, 90))
        excess = max(0.0, p90_m - mean_m)
        conc = p90_m / (mean_m + 1e-4)
        m_raw[i] = excess * math.log1p(conc)

    A = _rank_norm(m_raw) if float(m_raw.max()) > 0 else np.zeros(T, dtype=np.float64)
    med_m = float(np.median(m_raw[1:]))
    mad_m = float(np.median(np.abs(m_raw[1:] - med_m))) + 1e-6
    m_thr = med_m + 1.5 * mad_m
    motion_events = []
    in_ev, start_m = False, 0
    for i in range(1, T):
        if m_raw[i] > m_thr and not in_ev:
            in_ev, start_m = True, i
        elif (m_raw[i] <= m_thr or i == T - 1) and in_ev:
            end_m = i if m_raw[i] > m_thr else i - 1
            rep = start_m + int(np.argmax(m_raw[start_m:end_m + 1]))
            strength = float(np.sum(np.maximum(0.0, m_raw[start_m:end_m + 1] - m_thr)))
            motion_events.append(("motion", start_m, end_m, rep, math.log1p(max(strength, 0.0))))
            in_ev = False

    # Frame-level bounded multi-signal score f_i (Eq. 7, |K|=2: S and A)
    f_score = 0.5 * (S + A)

    # --- Candidate-frame construction (Eq. 8, M=512) ---
    L = min(T, max(512, B))
    ts = np.asarray(timestamps, dtype=np.float64)
    t_min, t_max = float(ts[0]), float(ts[-1])
    D = max(t_max - t_min, 1e-6)
    cell_idx = np.clip(((ts - t_min) / D * B).astype(np.int64), 0, B - 1)

    if T <= L:
        cands = list(range(T))
    else:
        cset = set()
        for q in range(B):
            members = np.where(cell_idx == q)[0]
            if len(members) > 0:
                cset.add(int(members[len(members) // 2]))
        for idx in np.linspace(0, T - 1, B, dtype=int):
            cset.add(int(idx))
        all_ev = sorted(visual_events + motion_events, key=lambda e: -e[4])
        for ev in all_ev:
            if len(cset) >= L:
                break
            cset.add(int(ev[3]))
        for idx in np.argsort(-f_score):
            if len(cset) >= L:
                break
            cset.add(int(idx))
        cands = sorted(cset)

    # --- Event-frame affinity matrix a_{e, i} (Eq. 9-11) ---
    src_dt = D / max(T - 1, 1)
    families = {}
    if visual_events:
        families["visual"] = visual_events
    if motion_events:
        families["motion"] = motion_events
    n_fam = max(len(families), 1)

    events_flat = []
    weights = []
    for q_name, ev_list in families.items():
        denom = sum(e[4] for e in ev_list) + 1e-9
        for e in ev_list:
            events_flat.append(e)
            weights.append((1.0 / n_fam) * (e[4] / denom))
    weights = np.asarray(weights, dtype=np.float64)

    C_len = len(cands)
    E_len = len(events_flat)
    aff = np.zeros((E_len, C_len), dtype=np.float64)
    cand_arr = np.asarray(cands, dtype=np.int64)
    cand_ts = ts[cand_arr]
    cand_hists = hists[cand_arr]
    cand_ph = phashes[cand_arr]

    for ei, (etype, a, b, rep, _ell) in enumerate(events_flat):
        ta, tb = float(ts[a]), float(ts[b])
        sigma = max(tb - ta, src_dt)
        dist = np.where(cand_ts < ta, ta - cand_ts, np.where(cand_ts > tb, cand_ts - tb, 0.0))
        tau = np.exp(-dist / sigma)
        # Fast content compatibility phi against event representative & endpoints (bounded lightweight visual sim)
        ev_pts = sorted(set([a, rep, b]))
        best_phi = np.zeros(C_len, dtype=np.float64)
        for ep in ev_pts:
            h_sim = 1.0 - 0.5 * np.abs(cand_hists - hists[ep]).sum(axis=1)
            p_sim = np.mean(cand_ph == phashes[ep], axis=1)
            best_phi = np.maximum(best_phi, 0.5 * (h_sim + p_sim))
        z = S[cand_arr] if etype == "visual" else A[cand_arr]
        aff[ei] = np.clip(tau * best_phi * z, 0.0, 1.0)

    # --- Dynamic Rescoring iterative selection (Eq. 12-18, rho=0.85) ---
    rho = 0.85
    delta = D / max(B, 1)
    cell_occ = np.zeros(B, dtype=np.int64)
    cand_cells = cell_idx[cand_arr]
    cand_f = f_score[cand_arr]
    cov = np.zeros(E_len, dtype=np.float64)
    selected_pos = []
    used = np.zeros(C_len, dtype=bool)
    sel_ts = []

    for step in range(B):
        avail = np.where(~used)[0]
        if len(avail) == 0:
            break
        min_occ = int(cell_occ[cand_cells[avail]].min())
        elig = avail[cell_occ[cand_cells[avail]] == min_occ]

        # Additional event coverage g_i (Eq. 13)
        gains = np.maximum(aff[:, elig] - cov[:, None], 0.0)
        g_vals = weights @ gains

        # Temporal distance factor d_i (Eq. 15)
        if step == 0:
            d_vals = np.ones(len(elig), dtype=np.float64)
        else:
            sel_t_arr = np.asarray(sel_ts, dtype=np.float64)
            min_dt = np.min(np.abs(cand_ts[elig, None] - sel_t_arr[None, :]), axis=1)
            d_vals = np.minimum(1.0, min_dt / delta)

        u_vals = (rho * (cand_f[elig] / B) + (1.0 - rho) * g_vals) * d_vals
        best_local = int(elig[int(np.argmax(u_vals))])
        used[best_local] = True
        selected_pos.append(int(cand_arr[best_local]))
        sel_ts.append(float(cand_ts[best_local]))
        cell_occ[cand_cells[best_local]] += 1
        cov = np.maximum(cov, aff[:, best_local])

    selected = sorted(set(selected_pos))
    return selected, {
        "select_sec": round(time.time() - t0, 3),
        "n_visual_events": len(visual_events),
        "n_motion_events": len(motion_events),
        "candidate_count": C_len,
        "returned_count": len(selected),
    }
