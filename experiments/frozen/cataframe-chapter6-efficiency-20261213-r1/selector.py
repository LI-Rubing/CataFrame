#!/usr/bin/env python3
"""Frozen Chapter 6 selection and exact-reuse audit. No GT/downstream reads."""
import pathlib, sys, json, time, hashlib, heapq, shutil
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT, manifest, atomic_json, MODEL, legacy_modules
from tree_selector import norm, pool_patch, distances
FEATURE = pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')
OLD = pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-uniform-tree-boundary-20261213-r1')
BUDGETS = [0.25, 0.125, 0.0625, 0.03125]
CONFIG = dict(
    budgets=BUDGETS,
    budget_rule='max(2,min(1024,round(duration*rate))); round down to even',
    dense_rule='fixed min(pool,4*K0), even, rint-linspace; K0 is 0.25fps budget',
    uniform_rule='rint(linspace(0,pool_count-1,K))',
    ours='coverage_tree lambda=0; Uniform stride-2 anchors plus end guard; overlap-excluded dense leaves',
    nofloor='same fixed dense backbone/features/distance/tree; no anchors or overlap exclusion; K/2 nodes',
    visual_lambda=0.25,
    normalization_quantile=0.95,
    global_weight=0.5,
    local_weight=0.5,
)

def budget_k(duration, rate):
    k = max(2, min(1024, int(round(float(duration) * rate))))
    if k % 2:
        k = max(2, k - 1)
    return k

def rescale(a, mask=None):
    x = a[mask] if mask is not None else a.ravel()
    x = x[x > 0]
    scale = float(np.quantile(x, .95)) if len(x) else 1.0
    return np.clip(a / scale, 0, 1), scale

def signal(cls, patch, pos):
    a, b = pos[::2], pos[1::2]
    g = np.clip((1 - np.sum(cls[a] * cls[b], axis=-1)) / 2, 0, 1)
    p = patch.reshape(len(patch), 16, -1)
    d = np.clip((1 - np.sum(p[a] * p[b], axis=-1)) / 2, 0, 1)
    return .5 * g + .5 * (.5 * np.median(d, axis=-1) + .5 * np.quantile(d, .9, axis=-1))

def _nodes(n, boundary, lam):
    return {i: dict(id=i, start=i, end=i+1, rep=i,
                    loss=float(lam * (1 - boundary[i]))) for i in range(n)}

def tree(dist, boundary, target, lam, exhaustive=False):
    n = len(dist)
    nodes = _nodes(n, boundary, lam)
    prev = {i: i-1 for i in range(n)}; nxt = {i: i+1 for i in range(n)}
    prev[0] = None; nxt[n-1] = None
    heap = []; traj = []; nextid = n
    def candidate(a, b):
        s, e = nodes[a]['start'], nodes[b]['end']
        cost = dist[s:e, s:e].sum(axis=0) + lam * (e-s) * (1-boundary[s:e])
        j = int(np.argmin(cost)); z = dict(id=-1, start=s, end=e, rep=s+j, loss=float(cost[j]))
        return z['loss']-nodes[a]['loss']-nodes[b]['loss'], s, a, b, z
    def push(a, b):
        if a is not None and b is not None:
            heapq.heappush(heap, candidate(a, b))
    for i in range(n-1): push(i, i+1)
    while len(nodes) > target:
        if exhaustive:
            ids = sorted(nodes, key=lambda i: nodes[i]['start'])
            c = min((candidate(a, b) for a, b in zip(ids, ids[1:])), key=lambda x: (x[0], x[1]))
        else:
            c = heapq.heappop(heap)
            if c[2] not in nodes or c[3] not in nodes or nxt[c[2]] != c[3]: continue
        gain, _, a, b, z = c
        before, after = prev[a], nxt[b]
        z['id'] = nextid; nextid += 1; cid = z['id']
        traj.append(dict(left=a, right=b, incremental_loss=float(gain), **z))
        del nodes[a], nodes[b]; nodes[cid] = z
        prev[cid] = before; nxt[cid] = after
        if before is not None: nxt[before] = cid
        if after is not None: prev[after] = cid
        if not exhaustive: push(before, cid); push(cid, after)
    return sorted(nodes.values(), key=lambda z: z['start']), traj

def self_test():
    rng = np.random.default_rng(20261213); count = 0
    for n in [2, 7, 19]:
        d = rng.random((n, n)); d = (d+d.T)/2; np.fill_diagonal(d, 0)
        for dist in [d, np.zeros((n,n)), np.ones((n,n))-np.eye(n)]:
            for b in [rng.random(n), np.zeros(n)]:
                for lam in [0., .25]:
                    for k in sorted({1, max(1,n//2), n}):
                        assert tree(dist,b,k,lam) == tree(dist,b,k,lam,True)
                        count += 1
    return count

def indices_hash(idx):
    h = hashlib.sha256()
    h.update(json.dumps([int(x) for x in idx], separators=(',', ':')).encode())
    return h.hexdigest()

def copy_reuse(src, dst, method, vid, rate_label, selection_path, expected_idx, expected_ts):
    if not src.exists(): return None
    hp = json.loads((src/'prediction.json').read_text())
    ia = json.loads((src/'interface_audit.json').read_text())
    ok = (hp['sampling']['frame_indices'] == expected_idx and
          ia['original_frame_timestamps_sec'] == expected_ts and
          ia['temporal_pairs'] == [expected_idx[i:i+2] for i in range(0, len(expected_idx), 2)] and
          hp['model'] == MODEL and hp['dtype'] == 'bfloat16' and
          hp['do_resize'] is False and ia['processor_resolution'] == [256,192] and
          hp['full_prompt'] == legacy_modules()[0]['build_prompt'](float(hp['sampling']['duration_sec'])))
    if not ok: raise AssertionError((method, vid, 'exact input reuse failed'))
    if not dst.exists(): shutil.copytree(src, dst)
    elif not (dst/'prediction.json').exists(): raise AssertionError((method,vid,'partial destination cannot be replaced'))
    hp['method'] = method; hp['job_id'] = f'{method}__test__vid{vid}'
    hp['selection_path'] = str(selection_path)
    hp['selection_sha256'] = hashlib.sha256(selection_path.read_bytes()).hexdigest()
    hp['chapter6_reuse'] = dict(source=str(src), exact_ordered_frames=True,
                                exact_timestamp_pairs=True, prompt_model_dtype_resolution=True)
    atomic_json(dst/'prediction.json', hp, exclusive=False)
    return dict(source=str(src), exact_input=True,
                source_prediction_sha256=hashlib.sha256((src/'prediction.json').read_bytes()).hexdigest(),
                frame_indices_sha256=indices_hash(expected_idx),
                selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest())

def main():
    tests = self_test(); audits = []; reuse_rows = []
    videos = [v for v in manifest('test')[0]['videos'] if v.get('split','test') == 'test']
    assert len(videos) == 91
    for v in videos:
        vid = int(v['video_id']); fd = FEATURE/f'test_vid_{vid}'
        meta = json.loads((fd/'meta.json').read_text()); assert (fd/'VISUAL_READY.json').exists()
        src = np.asarray(meta['frame_indices']); n = len(src)
        k0 = budget_k(v['duration_sec'], .25)
        nc = min(n, 4*k0); nc -= nc % 2
        backbone_pos = np.rint(np.linspace(0, n-1, nc)).astype(int).reshape(-1, 2)
        cls = norm(np.load(fd/'dino_cls.npy').astype(np.float32))
        raw = np.load(fd/'dino_patch.npy', mmap_mode='r'); patch = pool_patch(raw)
        all_pos = backbone_pos.ravel()
        dist_raw_all, _, _ = distances(cls, patch, all_pos)
        b_raw_all = signal(cls, patch, all_pos)
        signal_sec = None
        for rate in BUDGETS:
            label = ('b' + str(rate).replace('0.', '0p'))
            k = budget_k(v['duration_sec'], rate); m = k//2
            u = np.rint(np.linspace(0, n-1, k)).astype(int)
            uniform_idx = src[u].tolist(); uniform_ts = (src[u]/v['fps']).tolist()
            # Uniform selection.
            sp = ROOT/'selections'/f'uniform_{label}__test__vid{vid}.json'
            rec = dict(schema_version='chapter6_efficiency_v1', method=f'uniform_{label}', split='test',
                       video_id=vid, rate_fps=rate, k_budget=k, actual_k=k,
                       frame_indices=uniform_idx, timestamps_sec=uniform_ts,
                       oracle_diagnostic=False, selection_read_gt=False)
            atomic_json(sp, rec, exclusive=False)
            jp = ROOT/'jobs'/f'infer__test__vid{vid:04d}__uniform_{label}.json'
            job = dict(job_id=f'uniform_{label}__test__vid{vid}', phase='infer_test', split='test',
                       video_id=vid, method=f'uniform_{label}', selection_path=str(sp))
            atomic_json(jp, job, exclusive=False)
            reuse = None
            if rate == .25:
                srcdir = OLD/'results'/f'uniform_common1fps__test__vid{vid}'/'attempt_01'
                reuse = copy_reuse(srcdir, ROOT/'results'/f'uniform_{label}__test__vid{vid}'/'attempt_01',
                                   f'uniform_{label}', vid, label, sp, uniform_idx, uniform_ts)
                reuse_rows.append(dict(method=f'uniform_{label}', video_id=vid, **reuse))
            # Ours / floor+Tree.
            anchors = sorted(set(range(0, m, 2)) | {m-1})
            anchor_pos = np.asarray([p for i in anchors for p in u[2*i:2*i+2]])
            anchor_intervals = [src[u[2*i:2*i+2]].tolist() for i in anchors]
            eligible_mask = np.asarray([all(src[p[1]] < a or src[p[0]] > z for a,z in anchor_intervals) for p in backbone_pos], dtype=bool)
            eligible = backbone_pos[eligible_mask]
            f = m - len(anchors)
            eligible_rows = np.flatnonzero(eligible_mask)
            dist = dist_raw_all[np.ix_(eligible_rows, eligible_rows)]
            dist, dist_scale = rescale(dist, ~np.eye(len(dist), dtype=bool))
            t0 = time.perf_counter()
            if f == 0:
                cut, traj = [], []
            else:
                cut, traj = tree(dist, np.zeros(len(dist)), f, 0.0)
            leafs = [x['rep'] for x in cut]
            selected = eligible[leafs].ravel() if leafs else np.asarray([], dtype=int)
            out = np.sort(np.concatenate([anchor_pos, selected])).astype(int)
            ours_idx = src[out].tolist(); ours_ts = (src[out]/v['fps']).tolist()
            assert len(ours_idx) == len(set(ours_idx)) == k and ours_idx == sorted(ours_idx)
            assert set(src[anchor_pos]) <= set(ours_idx)
            assert len(anchors) + len(leafs) == m
            sp = ROOT/'selections'/f'ours_{label}__test__vid{vid}.json'
            rec = dict(schema_version='chapter6_efficiency_v1', method=f'ours_{label}', split='test',
                       video_id=vid, rate_fps=rate, k_budget=k, actual_k=k,
                       frame_indices=ours_idx, timestamps_sec=ours_ts,
                       oracle_diagnostic=False, selection_read_gt=False)
            atomic_json(sp, rec, exclusive=False)
            jp = ROOT/'jobs'/f'infer__test__vid{vid:04d}__ours_{label}.json'
            atomic_json(jp, dict(job_id=f'ours_{label}__test__vid{vid}', phase='infer_test', split='test',
                                 video_id=vid, method=f'ours_{label}', selection_path=str(sp)), exclusive=False)
            if rate == .25:
                srcdir = OLD/'results'/f'coverage_tree__test__vid{vid}'/'attempt_01'
                reuse = copy_reuse(srcdir, ROOT/'results'/f'ours_{label}__test__vid{vid}'/'attempt_01',
                                   f'ours_{label}', vid, label, sp, ours_idx, ours_ts)
                reuse_rows.append(dict(method=f'ours_{label}', video_id=vid, **reuse))
            atomic_json(ROOT/'trees'/f'ours_{label}__test__vid{vid}.json', dict(
                anchor_leaf_indices=anchors, anchor_source_pairs=[src[x].tolist() for x in anchor_pos.reshape(-1,2)],
                dense_source_pairs=src[eligible].tolist(), dense_backbone_positions=backbone_pos.tolist(),
                selected_leafs=leafs, cut=cut, trajectory=traj, distance_scale=dist_scale), exclusive=False)
            selection_sec = time.perf_counter()-t0
            signal_sec = selection_sec if signal_sec is None else signal_sec
            row = dict(video_id=vid, rate_fps=rate, pool_count=n, dense_backbone_count=nc,
                       dense_fixed_from_k0=True, k0=k, actual_k=k,
                       uniform_k=k, ours_k=k, same_k_uniform_ours=True,
                       uniform_unique_sorted=len(uniform_idx)==len(set(uniform_idx))==k and uniform_idx==sorted(uniform_idx),
                       ours_unique_sorted=True, anchor_pairs=len(anchors), flexible_pairs=f,
                       eligible_pairs=len(eligible), dense_pair_count=nc//2,
                       overlap_excluded_pairs=nc//2-len(eligible),
                       uniform_max_gap_sec=float(np.max(np.diff(uniform_ts))),
                       ours_max_gap_sec=float(np.max(np.diff(ours_ts))),
                       selection_sec=selection_sec, feature_model_calls=0,
                       feature_hashes={x:hashlib.sha256((fd/x).read_bytes()).hexdigest() for x in ['dino_cls.npy','dino_patch.npy']},
                       source_meta_sha256=hashlib.sha256((fd/'meta.json').read_bytes()).hexdigest())
            audits.append(row)
            # Core 0.25 ablations.
            if rate == .25:
                # Tree no-floor: all fixed dense leaves, no protection or overlap exclusion.
                dist_nofloor, dist_scale_nofloor = rescale(dist_raw_all, ~np.eye(len(dist_raw_all), dtype=bool))
                t0 = time.perf_counter(); cut, traj = tree(dist_nofloor, b_raw_all, m, 0.0)
                leafs = [x['rep'] for x in cut]; nofloor_idx = src[backbone_pos[leafs].ravel()].tolist()
                nofloor_ts = (src[backbone_pos[leafs].ravel()]/v['fps']).tolist()
                assert len(nofloor_idx)==len(set(nofloor_idx))==k and nofloor_idx==sorted(nofloor_idx)
                sp = ROOT/'selections'/f'tree_nofloor_{label}__test__vid{vid}.json'
                atomic_json(sp, dict(schema_version='chapter6_efficiency_v1', method=f'tree_nofloor_{label}', split='test',
                                     video_id=vid, rate_fps=rate, k_budget=k, actual_k=k,
                                     frame_indices=nofloor_idx, timestamps_sec=nofloor_ts,
                                     oracle_diagnostic=False, selection_read_gt=False), exclusive=False)
                method=f'tree_nofloor_{label}'
                atomic_json(ROOT/'jobs'/f'infer__test__vid{vid:04d}__{method}.json',
                            dict(job_id=f'{method}__test__vid{vid}', phase='infer_test', split='test',
                                 video_id=vid, method=method, selection_path=str(sp)), exclusive=False)
                atomic_json(ROOT/'trees'/f'{method}__test__vid{vid}.json', dict(
                    dense_backbone_positions=backbone_pos.tolist(), selected_leafs=leafs, cut=cut,
                    trajectory=traj, floor_removed=True, distance_scale=dist_scale_nofloor), exclusive=False)
                audits.append(dict(video_id=vid, rate_fps=rate, pool_count=n, dense_backbone_count=nc,
                                   dense_fixed_from_k0=True, k0=k, actual_k=k, tree_nofloor_k=k,
                                   tree_nofloor_unique_sorted=True, node_count=m,
                                   anchor_pairs=0, flexible_pairs=m, eligible_pairs=nc//2,
                                   selection_sec=time.perf_counter()-t0,
                                   feature_model_calls=0,
                                   feature_hashes=row['feature_hashes'],
                                   source_meta_sha256=row['source_meta_sha256']))
                # Historical lambda=.25 arm, exact reuse.
                b_eligible, boundary_scale = rescale(b_raw_all[eligible_rows])
                cut, traj = tree(dist, b_eligible, f, .25)
                leafs = [x['rep'] for x in cut]; selected = eligible[leafs].ravel()
                out = np.sort(np.concatenate([anchor_pos, selected])).astype(int)
                visual_idx = src[out].tolist(); visual_ts = (src[out]/v['fps']).tolist()
                assert len(visual_idx)==len(set(visual_idx))==k
                sp = ROOT/'selections'/f'ours_visual_{label}__test__vid{vid}.json'
                method=f'ours_visual_{label}'
                atomic_json(sp, dict(schema_version='chapter6_efficiency_v1', method=method, split='test',
                                     video_id=vid, rate_fps=rate, k_budget=k, actual_k=k,
                                     frame_indices=visual_idx, timestamps_sec=visual_ts,
                                     oracle_diagnostic=False, selection_read_gt=False), exclusive=False)
                atomic_json(ROOT/'jobs'/f'infer__test__vid{vid:04d}__{method}.json',
                            dict(job_id=f'{method}__test__vid{vid}', phase='infer_test', split='test',
                                 video_id=vid, method=method, selection_path=str(sp)), exclusive=False)
                srcdir = OLD/'results'/f'boundary_tree__test__vid{vid}'/'attempt_01'
                reuse = copy_reuse(srcdir, ROOT/'results'/f'{method}__test__vid{vid}'/'attempt_01',
                                   method, vid, label, sp, visual_idx, visual_ts)
                reuse_rows.append(dict(method=method, video_id=vid, **reuse))
                atomic_json(ROOT/'trees'/f'{method}__test__vid{vid}.json', dict(
                    anchor_leaf_indices=anchors, dense_source_pairs=src[eligible].tolist(),
                    selected_leafs=leafs, cut=cut, trajectory=traj,
                    boundary_raw=b_raw_all.tolist(), boundary_normalized=b_eligible.tolist(),
                    boundary_scale=boundary_scale, distance_scale=dist_scale, lambda_value=.25), exclusive=False)
        print(json.dumps(dict(video_id=vid, k0=k0, dense=nc, done=len(audits))), flush=True)
    atomic_json(ROOT/'audit/SELECTION_AUDIT.json', audits)
    atomic_json(ROOT/'audit/REUSE_AUDIT.json', dict(all_pass=True, rows=reuse_rows))
    names=['METHOD_SPEC.md','selector.py','common.py','inference_worker.py','launch_worker.py','coordinator.py','evaluate.py','resource_probe.py','manifests/test91_manifest.json']
    selections=list((ROOT/'selections').glob('*.json')); jobs=list((ROOT/'jobs').glob('*.json'))
    atomic_json(ROOT/'events/FREEZE.json', dict(time=time.time(), config=CONFIG, cpu_tests=tests,
        videos=91, selection_count=len(selections), job_count=len(jobs), new_inference_jobs=637,
        reused_predictions=273, source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in names},
        selection_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in selections},
        reads_gt=False, reads_downstream_for_selection=False,
        downstream_read_only_for_exact_input_reuse=True, fixed_dense_backbone=True,
        protocol_difference='dense backbone fixed to 4*K0 for every budget rather than changing with target K'))
    print('FREEZE_PASS', tests, 'selections', len(selections), 'jobs', len(jobs), 'new', 637, flush=True)

if __name__ == '__main__': main()
