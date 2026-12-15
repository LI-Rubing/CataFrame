from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Sequence
import numpy as np
import torch

L = 3
M_TARGET = 10
ALPHA = 0.5
LOCAL_WEIGHT = 0.5
LOCAL_MMR_WEIGHT = 0.25
SHUFFLE_BASE = 20261213
MAX_LOCAL_FRAMES = 8


def l2norm(x: np.ndarray) -> np.ndarray:
    den = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(den, 1e-12)


def temporal_similarity(global_features: np.ndarray, l: int = L) -> np.ndarray:
    f = l2norm(np.asarray(global_features, dtype=np.float32))
    n = len(f)
    if n <= 2:
        return np.ones(n, dtype=np.float64)
    sim = np.ones(n, dtype=np.float64)
    for i in range(n):
        vals, weights = [], []
        for j in range(max(0, i-l), min(n, i+l+1)):
            if j == i:
                continue
            d = abs(i-j)
            vals.append(float(np.dot(f[i], f[j])))
            weights.append(1.0 - d/(l+1.0))
        sim[i] = float(np.dot(vals, weights) / np.sum(weights)) if vals else 1.0
    return sim


def initial_event_spans(sim: np.ndarray) -> list[tuple[int, int]]:
    n = len(sim)
    if n == 0:
        return []
    boundaries = [i for i in range(1, n-1) if sim[i] < sim[i-1] and sim[i] <= sim[i+1]]
    cuts = [0] + boundaries + [n]
    return [(cuts[i], cuts[i+1]) for i in range(len(cuts)-1) if cuts[i+1] > cuts[i]]


def aggregate_span(global_features: np.ndarray, span: tuple[int, int]) -> np.ndarray:
    s, e = span
    g = l2norm(np.asarray(global_features[s:e], dtype=np.float32))
    return l2norm(g.mean(axis=0))


def global_merge_cost(global_features: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> float:
    ga, gb = aggregate_span(global_features, a), aggregate_span(global_features, b)
    return float(np.clip(1.0 - np.dot(ga, gb), 0.0, 2.0))


def _patch_distance_block(patches, src_ids: np.ndarray, rep_id: int, radius: int = 1):
    # Deterministic quantile subsample bounds local-cost work for long candidate pools.
    src_ids = np.asarray(src_ids, dtype=np.int64)
    if len(src_ids) > MAX_LOCAL_FRAMES:
        take = np.linspace(0, len(src_ids)-1, num=MAX_LOCAL_FRAMES)
        src_ids = src_ids[np.unique(np.rint(take).astype(np.int64))]
    import torch
    if torch.is_tensor(patches):
        _, h, w, d = patches.shape
        rep = patches[rep_id].float()
        padded = torch.nn.functional.pad(rep.permute(2,0,1)[None], (radius,radius,radius,radius), mode='replicate')[0].permute(1,2,0)
        shifted=[]
        for dy in range(-radius,radius+1):
            for dx in range(-radius,radius+1):
                y0,x0=radius+dy,radius+dx
                shifted.append(padded[y0:y0+h,x0:x0+w].reshape(h*w,d))
        rep_ns=torch.stack(shifted,dim=1)
        src=patches[torch.as_tensor(src_ids,device=patches.device)].float().reshape(len(src_ids),h*w,d)
        sims=torch.einsum('mpd,pkd->mpk',src,rep_ns).amax(dim=2)
        dvals=torch.clamp((1.0-sims)/2.0,0.0,1.0)
        return 0.5*torch.median(dvals,dim=1).values + 0.5*torch.quantile(dvals,0.90,dim=1)
    _, h, w, d = patches.shape
    rep = np.asarray(patches[rep_id], dtype=np.float32)
    padded = np.pad(rep, ((radius,radius),(radius,radius),(0,0)), mode='edge')
    shifted = []
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            y0, x0 = radius+dy, radius+dx
            shifted.append(padded[y0:y0+h, x0:x0+w].reshape(h*w, d))
    rep_ns = np.stack(shifted, axis=1)
    src = np.asarray(patches[src_ids], dtype=np.float32).reshape(len(src_ids), h*w, d)
    sims = np.einsum('mpd,pkd->mpk', src, rep_ns, optimize=True).max(axis=2)
    dvals = np.clip((1.0 - sims)/2.0, 0.0, 1.0)
    return 0.5*np.median(dvals, axis=1) + 0.5*np.quantile(dvals, 0.90, axis=1)


def _patch_stats(patches, span):
    import torch
    s,e=span
    if torch.is_tensor(patches):
        x=patches[s:e].float(); return x.sum(dim=0), (x*x).sum(dim=0), e-s
    x=np.asarray(patches[s:e],dtype=np.float32); return x.sum(axis=0),(x*x).sum(axis=0),e-s


def local_merge_cost(global_features: np.ndarray, patches, events, i: int):
    import torch
    left,right=events[i],events[i+1];s,e=left['span'][0],right['span'][1];ids=np.arange(s,e)
    g=l2norm(np.asarray(global_features[s:e],dtype=np.float32));center=l2norm(g.mean(axis=0,keepdims=True))[0];rep_id=int(ids[int(np.argmax(g@center))])
    region_sum=left['patch_sum']+right['patch_sum'];region_sumsq=left['patch_sumsq']+right['patch_sumsq'];count=left['patch_count']+right['patch_count']
    if torch.is_tensor(patches):
        rep=patches[rep_id].float();mean=region_sum/count;mean_n=torch.nn.functional.normalize(mean,dim=-1)
        # Mean squared distance from event frames to their region centroid, /2.
        dispersion=torch.clamp((region_sumsq/count + (mean_n*mean_n).sum(dim=-1) - 2*(region_sum/count*mean_n).sum(dim=-1))/2.0,0,1)
        padded=torch.nn.functional.pad(mean_n.permute(2,0,1)[None],(1,1,1,1),mode='replicate')[0].permute(1,2,0)
        vals=[]
        for y in range(4):
            for x in range(4):
                neigh=padded[y:y+3,x:x+3].reshape(9,-1)
                best=(rep[y,x][None]*neigh).sum(dim=1).max()
                coverage=torch.clamp((1-best)/2.0,0,1)
                vals.append(0.5*coverage+0.5*dispersion[y,x])
        vals=torch.stack(vals);loss=(0.5*torch.median(vals)+0.5*torch.quantile(vals,0.90)).item()
        return float(loss),rep_id
    rep=np.asarray(patches[rep_id],dtype=np.float32);mean=region_sum/count;mn=mean/np.maximum(np.linalg.norm(mean,axis=-1,keepdims=True),1e-12)
    dispersion=np.clip((region_sumsq/count+(mn*mn).sum(-1)-2*(region_sum/count*mn).sum(-1))/2.0,0,1)
    padded=np.pad(mn,((1,1),(1,1),(0,0)),mode='edge');vals=[]
    for y in range(4):
        for x in range(4):
            neigh=padded[y:y+3,x:x+3].reshape(9,-1);best=float(np.max(neigh@rep[y,x]));coverage=np.clip((1-best)/2.0,0,1);vals.append(0.5*coverage+0.5*dispersion[y,x])
    vals=np.asarray(vals);return float(0.5*np.median(vals)+0.5*np.quantile(vals,0.90)),rep_id


def scramble_patches(patches, video_id: int):
    n = len(patches); order = np.arange(n); rng = np.random.default_rng(SHUFFLE_BASE + int(video_id)); rng.shuffle(order)
    if n > 1:
        for i in range(n):
            if order[i] == i:
                j = (i+1) % n; order[i], order[j] = order[j], order[i]
    if hasattr(patches, 'device'):
        import torch
        return patches[torch.as_tensor(order,device=patches.device,dtype=torch.long)]
    return np.asarray(patches[order], dtype=np.float32)


def partition_events(global_features: np.ndarray, patches, k: int, mode: str, video_id: int):
    import torch
    assert mode in {'paper','local','shuffled'}
    n = len(global_features)
    sim = temporal_similarity(global_features)
    spans = initial_event_spans(sim)
    f_all=l2norm(np.asarray(global_features,dtype=np.float32))
    p=None if mode=='paper' else (patches.float() if torch.is_tensor(patches) else np.asarray(patches,dtype=np.float32))
    if mode=='shuffled':p=scramble_patches(p,video_id)
    events=[]
    for i,sp in enumerate(spans):
        vec_sum=f_all[sp[0]:sp[1]].sum(axis=0)
        event={'id':i,'span':sp,'left':None,'right':None,'sum':vec_sum,'count':sp[1]-sp[0],'centroid':l2norm(vec_sum.reshape(1,-1))[0]}
        if mode!='paper':
            ps,pss,pc=_patch_stats(p,sp);event.update(patch_sum=ps,patch_sumsq=pss,patch_count=pc)
        events.append(event)
    trajectory = []
    next_id = len(events)
    target_m = max(1, min(M_TARGET, int(k), n))
    def pair_cost(i):
        a, b = events[i]['span'], events[i+1]['span']
        gc = float(np.clip(1.0-np.dot(events[i]['centroid'],events[i+1]['centroid']),0.0,2.0))
        if mode == 'paper':
            lc, rep = 0.0, int(a[0])
            total = gc
        else:
            lc, rep = local_merge_cost(global_features, p, events, i)
            total = (1.0-LOCAL_WEIGHT)*gc + LOCAL_WEIGHT*lc
        return (total, gc, lc, rep, a, b)

    # Incremental adjacent-cost queue: after one merge only the two newly
    # exposed boundaries need recomputation. Costs and tie-breaks are identical
    # to a full rescan, but complexity avoids an O(N^2) patch recomputation.
    costs = [pair_cost(i) for i in range(len(events)-1)] if len(events) > 1 else []
    while len(events) > target_m:
        total, gc, lc, rep, a, b = min(costs, key=lambda z: (z[0], z[1], z[4][0]))
        i = next(k for k, z in enumerate(costs) if z[0] == total and z[1] == gc and z[4] == a and z[5] == b)
        left, right = events[i], events[i+1]
        vec_sum=left['sum']+right['sum'];count=left['count']+right['count']
        merged={'id':next_id,'span':(a[0],b[1]),'left':left['id'],'right':right['id'],'sum':vec_sum,'count':count,'centroid':l2norm(vec_sum.reshape(1,-1))[0]}
        if mode!='paper':merged.update(patch_sum=left['patch_sum']+right['patch_sum'],patch_sumsq=left['patch_sumsq']+right['patch_sumsq'],patch_count=left['patch_count']+right['patch_count'])
        trajectory.append({
            'merge_index': len(trajectory), 'left_id': left['id'], 'right_id': right['id'],
            'new_id': next_id, 'source_span': [int(a[0]), int(b[1])],
            'left_span': [int(a[0]), int(a[1])], 'right_span': [int(b[0]), int(b[1])],
            'global_cost': float(gc), 'local_cost': float(lc),
            'total_cost': float(total), 'representative_pool_position': int(rep),
            'mode': mode,
        })
        events[i:i+2] = [merged]
        next_id += 1
        new_costs = costs[:max(0, i-1)]
        if i > 0:
            new_costs.append(pair_cost(i-1))
        if i < len(events)-1:
            new_costs.append(pair_cost(i))
        new_costs.extend(costs[i+2:])
        assert len(new_costs) == len(events)-1
        costs = new_costs
    return events, trajectory, sim

def _local_mmr_novelty(patches, anchors):
    """Robust same-region patch novelty relative to the initial BLIP anchors."""
    import torch
    ids=np.asarray(sorted(set(int(x) for x in anchors)),dtype=np.int64)
    n=int(patches.shape[0]); dim=int(patches.shape[-1])
    if torch.is_tensor(patches):
        regions=patches.reshape(n,16,dim).float()
        bank=regions[torch.as_tensor(ids,device=patches.device)].mean(dim=0)
        bank=torch.nn.functional.normalize(bank,dim=-1)
        cov=torch.einsum('nrd,rd->nr',regions,bank).clamp(-1.0,1.0)
        nov=(1.0-cov)/2.0
        out=0.5*torch.median(nov,dim=1).values+0.5*torch.quantile(nov,0.90,dim=1)
        return out.detach().cpu().numpy().astype(np.float32)
    regions=np.asarray(patches,dtype=np.float32).reshape(n,16,dim)
    bank=regions[ids].mean(axis=0)
    bank=bank/np.maximum(np.linalg.norm(bank,axis=-1,keepdims=True),1e-12)
    cov=np.clip(np.einsum('nrd,rd->nr',regions,bank),-1.0,1.0)
    nov=(1.0-cov)/2.0
    return (0.5*np.median(nov,axis=1)+0.5*np.quantile(nov,0.90,axis=1)).astype(np.float32)


def _unit_interval(x):
    x=np.asarray(x,dtype=np.float32)
    lo=float(np.min(x));hi=float(np.max(x))
    return (x-lo)/(hi-lo) if hi>lo else np.zeros_like(x)


def choose_final_frames_local_mmr(global_features: np.ndarray, patches, relevance: np.ndarray, events, k: int):
    """EFS MMR with a fixed local patch-coverage tie-break.

    The EFS-paper merge tree and event anchors are unchanged.  Within the same
    20-interval adaptive-MMR sweep, eligible candidates are ranked by a fixed
    blend of normalized BLIP relevance and robust same-region patch novelty
    relative to the ten initial anchors. No GT or downstream score is used.
    """
    f = l2norm(np.asarray(global_features, dtype=np.float32))
    rel = np.asarray(relevance, dtype=np.float64).reshape(-1)
    anchors = []
    for ev in events:
        s, e = ev['span']
        anchors.append(int(s + np.argmax(rel[s:e])))
    anchors = sorted(set(anchors))
    k = min(int(k), len(f))
    if len(anchors) >= k:
        return anchors[:k], {'anchor_count': len(anchors), 'threshold_layers': 0,
                             'underfilled': False, 'local_mmr_weight': LOCAL_MMR_WEIGHT}
    local_novelty=_unit_interval(_local_mmr_novelty(patches,anchors))
    combined=(1.0-LOCAL_MMR_WEIGHT)*_unit_interval(rel)+LOCAL_MMR_WEIGHT*local_novelty
    max_to_anchor = (f @ f[np.asarray(anchors,dtype=np.int64)].T).max(axis=1)
    mu, sigma = float(max_to_anchor.mean()), float(max_to_anchor.std())
    lo = float(np.clip(mu - ALPHA*sigma, 0.0, 1.0))
    hi = float(np.clip(mu + ALPHA*sigma, 0.0, 1.0))
    delta = (hi-lo)/20.0 if hi > lo else 1.0
    selected = set(anchors)
    ordered = sorted(range(len(rel)), key=lambda i: (-combined[i], -rel[i], i))
    theta, layers = lo, 0
    while len(selected) < k and theta <= hi + 1e-12:
        selected_ids=np.asarray(sorted(selected),dtype=np.int64)
        max_to_selected=(f @ f[selected_ids].T).max(axis=1)
        for idx in ordered:
            if len(selected) >= k:
                break
            if idx not in selected and float(max_to_selected[idx]) < theta:
                selected.add(idx)
        layers += 1
        if hi - lo <= 1e-12 or theta >= hi - 1e-12:
            break
        theta = min(theta+delta, hi)
    out = sorted(selected)
    if len(out) % 2 == 1 and len(out) > 2:
        out = out[:-1]
    return out, {'anchor_count': len(anchors), 'theta_strict': lo, 'theta_loose': hi,
                 'delta': delta, 'threshold_intervals': 20, 'threshold_layers': layers,
                 'loose_bound_evaluated': layers > 0 and (hi - lo <= 1e-12 or theta >= hi - 1e-12),
                 'local_mmr_weight': LOCAL_MMR_WEIGHT, 'local_region_grid':'4x4',
                 'local_correspondence':'same spatial region; median+Q90 over 16 regions',
                 'underfilled': len(out) < k}


def choose_final_frames(global_features: np.ndarray, relevance: np.ndarray, events, k: int):
    f = l2norm(np.asarray(global_features, dtype=np.float32))
    rel = np.asarray(relevance, dtype=np.float64).reshape(-1)
    anchors = []
    for ev in events:
        s, e = ev['span']
        anchors.append(int(s + np.argmax(rel[s:e])))
    anchors = sorted(set(anchors))
    k = min(int(k), len(f))
    if len(anchors) >= k:
        return anchors[:k], {'anchor_count': len(anchors), 'threshold_layers': 0, 'underfilled': False}
    init = np.asarray(anchors, dtype=np.int64)
    max_to_anchor = (f @ f[init].T).max(axis=1)
    mu, sigma = float(max_to_anchor.mean()), float(max_to_anchor.std())
    lo = float(np.clip(mu - ALPHA*sigma, 0.0, 1.0))
    hi = float(np.clip(mu + ALPHA*sigma, 0.0, 1.0))
    delta = (hi-lo)/20.0 if hi > lo else 1.0
    selected = set(anchors)
    ordered = sorted(range(len(rel)), key=lambda i: (-rel[i], i))
    theta, layers = lo, 0
    while len(selected) < k and theta <= hi + 1e-12:
        selected_ids=np.asarray(sorted(selected),dtype=np.int64)
        max_to_selected=(f @ f[selected_ids].T).max(axis=1)
        for idx in ordered:
            if len(selected) >= k:
                break
            if idx not in selected and float(max_to_selected[idx]) < theta:
                selected.add(idx)
        layers += 1
        # Preserve the fixed 20-interval strict-to-loose sweep.  The loose
        # boundary is evaluated once; once reached, stop even if K remains
        # underfilled.  The previous min(..., hi) update looped forever at hi.
        if hi - lo <= 1e-12 or theta >= hi - 1e-12:
            break
        theta = min(theta+delta, hi)
    out = sorted(selected)
    if len(out) % 2 == 1 and len(out) > 2:
        out = out[:-1]
    return out, {'anchor_count': len(anchors), 'theta_strict': lo, 'theta_loose': hi,
                 'delta': delta, 'threshold_intervals': 20, 'threshold_layers': layers,
                 'loose_bound_evaluated': layers > 0 and (hi - lo <= 1e-12 or theta >= hi - 1e-12),
                 'underfilled': len(out) < k}

# ---------------------------------------------------------------------------
# Ours v3: event-budgeted representative coverage (preregistered 2026-12-13).
# The EFS paper merge tree and anchors are unchanged.  Final K is allocated to
# merged events by real span length; within each event, equal-width temporal
# buckets receive one frame.  The anchor occupies its own bucket.  Other bucket
# frames are ranked by query relevance and same-region patch representativeness.
EVENT_RELEVANCE_WEIGHT = 0.75
EVENT_LOCAL_WEIGHT = 0.25
EVENT_LOCAL_QUANTILE = 0.10


def _event_local_representativeness(patches, span):
    """Return robust same-region representativeness for frames in one event.

    ``patches`` is the frozen 4x4 pooled DINO region tensor/array.  The event
    region bank is its normalized mean descriptor.  We aggregate coverage with
    0.5*median + 0.5*Q10 over the 16 corresponding regions.  Q10 penalizes a
    frame that is atypical in one skin/eye region without letting a single
    region dominate.  Higher is more representative.
    """
    import torch
    s, e = int(span[0]), int(span[1])
    if e <= s:
        return np.empty(0, dtype=np.float32)
    if torch.is_tensor(patches):
        x = patches[s:e].float().reshape(e-s, 16, -1)
        bank = torch.nn.functional.normalize(x.mean(dim=0), dim=-1)
        cov = torch.einsum('nrd,rd->nr', torch.nn.functional.normalize(x, dim=-1), bank).clamp(-1, 1)
        return (0.5*torch.median(cov, dim=1).values +
                0.5*torch.quantile(cov, EVENT_LOCAL_QUANTILE, dim=1)).detach().cpu().numpy().astype(np.float32)
    x = np.asarray(patches[s:e], dtype=np.float32).reshape(e-s, 16, -1)
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    bank = x.mean(axis=0)
    bank = bank / np.maximum(np.linalg.norm(bank, axis=-1, keepdims=True), 1e-12)
    cov = np.clip(np.einsum('nrd,rd->nr', x, bank, optimize=True), -1.0, 1.0)
    return (0.5*np.median(cov, axis=1) +
            0.5*np.quantile(cov, EVENT_LOCAL_QUANTILE, axis=1)).astype(np.float32)


def _allocate_event_budget(events, k):
    """Hamilton allocation by span length, with at least one frame/event."""
    lengths = np.asarray([max(1, int(ev['span'][1]-ev['span'][0])) for ev in events], dtype=np.float64)
    k = int(k)
    if k < len(events):
        raise ValueError((k, len(events)))
    base = np.ones(len(events), dtype=np.int64)
    remain = k - len(base)
    if remain:
        exact = remain * lengths / lengths.sum()
        add = np.floor(exact).astype(np.int64)
        leftover = remain - int(add.sum())
        order = sorted(range(len(events)), key=lambda i: (-(exact[i]-add[i]), events[i]['span'][0]))
        for i in order[:leftover]:
            add[i] += 1
        base += add
    assert int(base.sum()) == k
    return base.tolist()


def choose_final_frames_event_coverage(global_features, patches, relevance, events, k):
    """EFS tree -> event-length budget -> within-event temporal coverage.

    No GT, phase annotation, target instance, or downstream prediction is read.
    The selected count exactly equals the frozen even K; no padding is needed
    because each temporal bucket is non-empty whenever budget <= span length.
    """
    f = l2norm(np.asarray(global_features, dtype=np.float32))
    rel = np.asarray(relevance, dtype=np.float64).reshape(-1)
    k = min(int(k), len(f))
    budgets = _allocate_event_budget(events, k)
    rel_norm = _unit_interval(rel)
    selected = set()
    event_audit = []
    for ev, budget in zip(events, budgets):
        s, e = int(ev['span'][0]), int(ev['span'][1])
        anchor = int(s + np.argmax(rel[s:e]))
        # Stable chronological tie-break keeps the paper-style anchor identity.
        span_n = e-s
        bins = [(s + (j*span_n)//budget, s + ((j+1)*span_n)//budget) for j in range(budget)]
        anchor_bin = min(budget-1, ((anchor-s)*budget)//span_n)
        chosen = [anchor]
        local = _unit_interval(_event_local_representativeness(patches, (s,e)))
        for j, (bs, be) in enumerate(bins):
            if j == anchor_bin:
                continue
            candidates = list(range(bs, be))
            scores = [EVENT_RELEVANCE_WEIGHT*float(rel_norm[i]) +
                      EVENT_LOCAL_WEIGHT*float(local[i-s]) for i in candidates]
            chosen.append(candidates[int(np.argmax(scores))])
        chosen = sorted(set(int(x) for x in chosen))
        # Degenerate pools with duplicate/empty integer buckets are prevented by
        # budget <= span_n, but fill deterministically if a malformed cache
        # still leaves the event below budget.
        while len(chosen) < budget:
            candidates = [i for i in range(s,e) if i not in chosen]
            if not candidates:
                break
            i = max(candidates, key=lambda z: (
                EVENT_RELEVANCE_WEIGHT*float(rel_norm[z]) +
                EVENT_LOCAL_WEIGHT*float(local[z-s]), -z))
            chosen.append(i)
            chosen.sort()
        selected.update(chosen)
        event_audit.append(dict(source_span=[s,e], span_frames=span_n,
                                budget=int(budget), anchor=anchor, anchor_bucket=int(anchor_bin),
                                selected=[int(x) for x in chosen]))
    out = sorted(selected)
    if len(out) != k:
        raise RuntimeError(f'v3 expected exact K={k}, got {len(out)}')
    details = dict(anchor_count=len(events), event_count=len(events),
                   event_budget_method='Hamilton proportional to merged-event span; one minimum per event',
                   within_event_method='equal-width temporal buckets; anchor bucket plus one best representative per remaining bucket',
                   relevance_weight=EVENT_RELEVANCE_WEIGHT,
                   local_weight=EVENT_LOCAL_WEIGHT,
                   local_region_grid='4x4', local_correspondence='same spatial region',
                   local_aggregation='0.5*median cosine + 0.5*Q10 cosine to event region bank',
                   underfilled=False, exact_k=True, adaptive_mmr_used=False,
                   event_audit=event_audit)
    return out, details

# ---------------------------------------------------------------------------
# Ours v4: event-aware uniform-bin refinement (preregistered before val).
# This addresses v3's Edit/F1@25 regression by keeping one frame in every
# Uniform 0.25-fps temporal bucket. EFS merged events only provide local patch
# context; candidates cannot move across bucket boundaries.
EVENT_BIN_RELEVANCE_WEIGHT = 0.60
EVENT_BIN_LOCAL_WEIGHT = 0.20
EVENT_BIN_CENTER_WEIGHT = 0.20


def _event_local_map(patches, events, n):
    local_map = np.zeros(int(n), dtype=np.float32)
    covered = np.zeros(int(n), dtype=bool)
    for ev in events:
        s, e = int(ev['span'][0]), int(ev['span'][1])
        local_map[s:e] = _unit_interval(_event_local_representativeness(patches, (s,e)))
        covered[s:e] = True
    if not covered.all():
        raise RuntimeError(f'EFS events do not cover candidates: {int((~covered).sum())}')
    return local_map


def choose_final_frames_event_binned_uniform(global_features, patches, relevance, events, k):
    """One unique frame per frozen Uniform temporal bucket.

    Bin boundaries are ``floor(j*n/k)`` exactly as the common 0.25-fps Uniform
    arm. Within each bin, use the final EFS event only as patch context:
    ``0.60 relevance + 0.20 event-local representativeness + 0.20 center
    proximity``. One frame per bucket and chronological sorting preserve the
    temporal support that v3's event-length budget changed. No GT is read.
    """
    f = l2norm(np.asarray(global_features, dtype=np.float32))
    n = len(f)
    k = min(int(k), n)
    rel_norm = _unit_interval(np.asarray(relevance, dtype=np.float64).reshape(-1))
    local = _event_local_map(patches, events, n)
    selected = []
    bins = []
    for j in range(k):
        s = (j*n)//k
        e = ((j+1)*n)//k
        if e <= s:
            raise RuntimeError(f'empty temporal bucket {(j,s,e,n,k)}')
        center = (s+e-1)/2.0
        half = max((e-s-1)/2.0, 0.5)
        candidates = list(range(s,e))
        scored = []
        for i in candidates:
            temporal_center = float(np.clip(1.0 - abs(i-center)/half, 0.0, 1.0))
            score = (EVENT_BIN_RELEVANCE_WEIGHT*float(rel_norm[i]) +
                     EVENT_BIN_LOCAL_WEIGHT*float(local[i]) +
                     EVENT_BIN_CENTER_WEIGHT*temporal_center)
            scored.append((score, temporal_center, -abs(i-center), -i, i))
        best = max(scored)
        selected.append(best[-1])
        bins.append(dict(bucket=j, source_span=[s,e], selected=int(best[-1]),
                         score=float(best[0]), center_score=float(best[1])))
    out = sorted(int(x) for x in selected)
    if len(out) != k or len(set(out)) != k:
        raise RuntimeError(f'v4 expected exact K={k}, got {len(out)} unique={len(set(out))}')
    details = dict(anchor_count=len(events), event_count=len(events),
                   event_budget_method='one frame in each frozen Uniform temporal bucket',
                   within_event_method='event-local patch context; fixed temporal buckets',
                   relevance_weight=EVENT_BIN_RELEVANCE_WEIGHT,
                   local_weight=EVENT_BIN_LOCAL_WEIGHT,
                   center_weight=EVENT_BIN_CENTER_WEIGHT,
                   local_region_grid='4x4', local_correspondence='same spatial region',
                   local_aggregation='0.5*median cosine + 0.5*Q10 cosine to containing event bank',
                   underfilled=False, exact_k=True, adaptive_mmr_used=False,
                   temporal_buckets=bins)
    return out, details



# ---------------------------------------------------------------------------
# Ours v5: Uniform temporal skeleton with local-aware EFS event anchors.
# Preregistered before any v5 downstream evaluation.  The existing EFS merge
# tree is unchanged.  Exactly the Equal-Uniform K chronological bins are used
# as the temporal skeleton; at most one frame per bin is changed.  A bin may
# change only when a final EFS event supplies its anchor.
V5_RELEVANCE_WEIGHT = 0.75
V5_LOCAL_WEIGHT = 0.25
V5_LOCAL_Q = 0.10


def uniform_k_positions(candidate_count: int, k: int) -> np.ndarray:
    """Frozen common-pool Uniform rule used by the 0.25 fps main comparison."""
    n=int(candidate_count); k=min(int(k),n)
    return np.asarray(sorted(set(int(round(x)) for x in
        np.linspace(0, n-1, num=k, dtype=np.float64))), dtype=np.int64)


def choose_final_frames_uniform_event_anchors(global_features, patches,
                                               relevance, events, k):
    """Keep every Uniform bin and replace only bins owned by EFS event anchors.

    Each final event proposes one anchor maximizing a fixed blend of min-max
    BLIP relevance and min-max same-region local representativeness.  If two
    events map to the same Uniform bin, only the higher-scoring anchor can
    replace that bin.  Thus the output has exactly Uniform's K bins, unique
    true frames, and no changed distribution of temporal coverage.
    """
    f=l2norm(np.asarray(global_features,dtype=np.float32))
    rel=np.asarray(relevance,dtype=np.float64).reshape(-1)
    n=len(f); k=min(int(k),n)
    base=uniform_k_positions(n,k)
    assert len(base)==k
    proposals=[]
    for event_index,ev in enumerate(events):
        s,e=map(int,ev['span'])
        if e<=s: continue
        rr=rel[s:e]
        rn=_unit_interval(rr)
        lr=_event_local_representativeness(patches,(s,e))
        ln=_unit_interval(lr) if len(lr) else np.zeros_like(rr,dtype=np.float32)
        score=V5_RELEVANCE_WEIGHT*rn + V5_LOCAL_WEIGHT*ln
        local_idx=int(np.argmax(score))
        pos=s+local_idx
        # Assign each event anchor to the Uniform anchor whose Voronoi bin
        # contains it. Boundaries are midpoints between consecutive U_q.
        # This differs from a separate linspace(0,n,k+1) partition only at
        # rounding boundaries and guarantees no cross-bin duplicate.
        boundaries=(base[:-1].astype(np.float64)+base[1:].astype(np.float64))/2.0
        bucket=min(k-1,int(np.searchsorted(boundaries,pos,side='right')))
        proposals.append(dict(event_index=event_index,event_span=[s,e],
            pool_position=pos,source_score=float(score[local_idx]),
            normalized_relevance=float(rn[local_idx]),
            normalized_local_representativeness=float(ln[local_idx]),
            uniform_bucket=bucket,uniform_position=int(base[bucket])))
    by_bucket={}
    for p in proposals:
        q=p['uniform_bucket']
        if q not in by_bucket or p['source_score']>by_bucket[q]['source_score']:
            by_bucket[q]=p
    out=base.copy(); changed=[]
    for q,p in sorted(by_bucket.items()):
        if int(out[q])!=int(p['pool_position']):
            # A replacement can equal U_q itself; it cannot equal U_r for r!=q
            # because midpoint bins are disjoint and contain their own U.
            assert int(p['pool_position']) not in set(int(x) for j,x in enumerate(out) if j!=q)
            changed.append(dict(bucket=q,from_pool_position=int(out[q]),
                to_pool_position=int(p['pool_position']),**p))
            out[q]=int(p['pool_position'])
    out=np.sort(out).astype(np.int64)
    assert len(out)==k and len(set(out.tolist()))==k
    details=dict(method='efs_uniform_event_anchors_v5',
        exact_k=True,k=k,candidate_count=n,event_count=len(events),
        uniform_bin_rule='sorted round(linspace(0,n-1,k)); identical common-pool rule',
        event_anchor_weight={'blip_relevance':V5_RELEVANCE_WEIGHT,
                             'local_representativeness':V5_LOCAL_WEIGHT},
        local_quantile=V5_LOCAL_Q,
        events_proposing_anchors=len(proposals),proposals=proposals,
        changed_bins=len(changed),changed_frames=changed,
        uniform_overlap=k-len(changed),
        selection_read_gt=False,downstream_scores_read=False,
        no_grid_search=True)
    return out.tolist(),details
