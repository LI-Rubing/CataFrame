#!/usr/bin/env python3
"""Val10 cost measurement worker. No GT, no test91, no parameter changes."""
import argparse, hashlib, json, os, pathlib, sys, time, traceback
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, AutoModelForImageTextToText
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT, MODEL, DINO_PATH, manifest, load_pool, processor_inputs, atomic_json, legacy_modules, load_functions
from tree_selector import norm, pool_patch, distances
from selector import tree

ap = argparse.ArgumentParser()
ap.add_argument('--gpu', type=int, required=True)
ap.add_argument('--worker-index', type=int, required=True)
args = ap.parse_args()
torch.set_num_threads(2)
os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')
gpu = args.gpu
worker = args.worker_index
pid = os.getpid()
root = ROOT
events = root / 'events'
events.mkdir(exist_ok=True, parents=True)
logs = root / 'logs'
logs.mkdir(exist_ok=True, parents=True)
feature_cache = root / 'feature_cache'
feature_cache.mkdir(exist_ok=True, parents=True)
results = root / 'results'
results.mkdir(exist_ok=True, parents=True)
rows_dir = events / 'cost_rows'
rows_dir.mkdir(exist_ok=True, parents=True)
hardware_path = events / f'hardware_gpu{gpu}.json'
model_load_path = events / f'model_load_gpu{gpu}.json'

def status(state, **kw):
    row = dict(time=time.time(), physical_gpu=gpu, worker_index=worker, pid=pid, state=state, **kw)
    atomic_json(events / f'cost_gpu{gpu}' / f'{time.time_ns()}__{pid}__{state}.json', row)
    print('STATUS', json.dumps(row), flush=True)

def write_hardware():
    props = torch.cuda.get_device_properties(0)
    data = dict(time=time.time(), hostname=os.uname().nodename, physical_gpu=gpu, worker_index=worker, pid=pid,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), device_name=props.name,
                device_uuid=str(props.uuid), total_memory_gib=props.total_memory / 2**30,
                cuda_version=torch.version.cuda, torch_version=torch.__version__,
                model=MODEL, dino_path=DINO_PATH)
    atomic_json(hardware_path, data, exclusive=False)

def budget_k(duration, rate):
    k = max(2, min(1024, int(round(float(duration) * rate))))
    if k % 2:
        k = max(2, k - 1)
    return k

def extract_features(v, dproc, dmodel):
    vid = int(v['video_id'])
    fd = feature_cache / f'val_vid_{vid}'
    fd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    frames, meta = load_pool(vid, v)
    pool_decode_sec = time.perf_counter() - t0
    atomic_json(fd / 'meta.json', meta, exclusive=False)
    cls_list = []
    patch_list = []
    dino_processor_sec = 0.0
    dino_forward_sec = 0.0
    with torch.inference_mode():
        for s in range(0, len(frames), 16):
            batch = [Image.fromarray(x) for x in frames[s:s+16]]
            t = time.perf_counter()
            inp = dproc(images=batch, return_tensors='pt').to('cuda:0', dtype=torch.float16)
            dino_processor_sec += time.perf_counter() - t
            t = time.perf_counter()
            out = dmodel(**inp).last_hidden_state.float()
            dino_forward_sec += time.perf_counter() - t
            p = out[:, 1:]
            if p.shape[1] != 256:
                raise RuntimeError(f'patch count {p.shape[1]}')
            cls_list.append(torch.nn.functional.normalize(out[:, 0], dim=-1).half().cpu().numpy())
            patch_list.append(torch.nn.functional.normalize(p, dim=-1).half().cpu().numpy())
    cls = np.concatenate(cls_list, axis=0).astype(np.float16)
    patch = np.concatenate(patch_list, axis=0).reshape(len(frames), 16, 16, -1)
    np.save(fd / 'dino_cls.npy', cls, allow_pickle=False)
    np.save(fd / 'dino_patch.npy', patch, allow_pickle=False)
    dino_extract_sec = dino_processor_sec + dino_forward_sec
    return dict(video_id=vid, pool_decode_sec=pool_decode_sec, dino_processor_sec=dino_processor_sec,
                dino_forward_sec=dino_forward_sec, dino_extract_sec=dino_extract_sec,
                candidate_count=len(frames), feature_cls_shape=list(cls.shape),
                feature_patch_shape=list(patch.shape), feature_cache=str(fd))

def load_features_and_select(v, rate, method):
    vid = int(v['video_id'])
    fd = feature_cache / f'val_vid_{vid}'
    meta = json.loads((fd / 'meta.json').read_text())
    src = np.asarray(meta['frame_indices'])
    n = len(src)
    k0 = budget_k(v['duration_sec'], 0.25)
    nc = min(n, 4 * k0)
    nc -= nc % 2
    backbone_pos = np.rint(np.linspace(0, n - 1, nc)).astype(int).reshape(-1, 2)
    if method == 'uniform':
        k = budget_k(v['duration_sec'], rate)
        u = np.rint(np.linspace(0, n - 1, k)).astype(int)
        idx = src[u].tolist()
        ts = (src[u] / v['fps']).tolist()
        return dict(video_id=vid, method=method, rate_fps=rate, k_budget=k, actual_k=k,
                    frame_indices=idx, timestamps_sec=ts, selection_sec=0.0,
                    feature_load_sec=0.0, patch_pool_sec=0.0, distance_sec=0.0, tree_sec=0.0,
                    dense_backbone_count=nc, candidate_count=n)
    if method == 'ours':
        k = budget_k(v['duration_sec'], rate)
        m = k // 2
        u = np.rint(np.linspace(0, n - 1, k)).astype(int)
        t0 = time.perf_counter()
        cls = norm(np.load(fd / 'dino_cls.npy').astype(np.float32))
        raw = np.load(fd / 'dino_patch.npy', mmap_mode='r')
        feature_load_sec = time.perf_counter() - t0
        t0 = time.perf_counter()
        patch = pool_patch(raw)
        patch_pool_sec = time.perf_counter() - t0
        all_pos = backbone_pos.ravel()
        t0 = time.perf_counter()
        dist_raw_all, _, _ = distances(cls, patch, all_pos)
        distance_sec = time.perf_counter() - t0
        anchors = sorted(set(range(0, m, 2)) | {m - 1})
        anchor_pos = np.asarray([p for i in anchors for p in u[2 * i:2 * i + 2]])
        anchor_intervals = [src[u[2 * i:2 * i + 2]].tolist() for i in anchors]
        eligible_mask = np.asarray([all(src[p[1]] < a or src[p[0]] > z for a, z in anchor_intervals) for p in backbone_pos], dtype=bool)
        eligible = backbone_pos[eligible_mask]
        f = m - len(anchors)
        eligible_rows = np.flatnonzero(eligible_mask)
        dist = dist_raw_all[np.ix_(eligible_rows, eligible_rows)]
        x = dist[~np.eye(len(dist), dtype=bool)]
        x = x[x > 0]
        scale = float(np.quantile(x, 0.95)) if len(x) else 1.0
        dist = np.clip(dist / scale, 0, 1)
        t0 = time.perf_counter()
        if f == 0:
            cut, traj = [], []
        else:
            cut, traj = tree(dist, np.zeros(len(dist)), f, 0.0)
        tree_sec = time.perf_counter() - t0
        leafs = [x['rep'] for x in cut]
        selected = eligible[leafs].ravel() if leafs else np.asarray([], dtype=int)
        out = np.sort(np.concatenate([anchor_pos, selected])).astype(int)
        idx = src[out].tolist()
        ts = (src[out] / v['fps']).tolist()
        selection_sec = feature_load_sec + patch_pool_sec + distance_sec + tree_sec
        return dict(video_id=vid, method=method, rate_fps=rate, k_budget=k, actual_k=k,
                    frame_indices=idx, timestamps_sec=ts, selection_sec=selection_sec,
                    feature_load_sec=feature_load_sec, patch_pool_sec=patch_pool_sec,
                    distance_sec=distance_sec, tree_sec=tree_sec, dense_backbone_count=nc,
                    candidate_count=n, anchor_pairs=len(anchors), flexible_pairs=f,
                    eligible_pairs=len(eligible), distance_scale=scale)

def run_vlm(v, selection, repetition, processor, model, rwv, dec):
    vid = int(v['video_id'])
    method = selection['method']
    rate = selection['rate_fps']
    label = ('b' + str(rate).replace('0.', '0p'))
    outdir = results / f'{method}_{label}_val_vid_{vid}_rep{repetition}'
    outdir.mkdir(parents=True, exist_ok=True)
    idx = selection['frame_indices']
    t0 = time.perf_counter()
    frames, info = dec['decode_specific_frames'](v['video_path'], idx, max_pixels=50176)
    decode_sec = time.perf_counter() - t0
    assert info['frame_indices'] == idx and info['actual_num_frames'] == len(idx) and info['resized_resolution'] == [256, 192]
    prompt = rwv['build_prompt'](v['duration_sec'])
    t0 = time.perf_counter()
    inputs, audit = processor_inputs(processor, frames, v, idx, prompt)
    processor_sec = time.perf_counter() - t0
    inputs = {k: (x.to('cuda:0') if hasattr(x, 'to') else x) for k, x in inputs.items()}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=4096, do_sample=False, temperature=None, top_p=None, top_k=None, return_dict_in_generate=True)
    torch.cuda.synchronize()
    generation_sec = time.perf_counter() - t0
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    new = out.sequences[0, audit['input_token_count']:]
    raw = processor.tokenizer.decode(new, skip_special_tokens=True)
    (outdir / 'raw_response.txt').write_text(raw)
    segments, invalid, parse_error = rwv['parse_segments'](raw, v['duration_sec'])
    inference_total_sec = decode_sec + processor_sec + generation_sec
    return dict(video_id=vid, method=method, rate_fps=rate, repetition=repetition,
                decode_sec=decode_sec, processor_sec=processor_sec, generation_sec=generation_sec,
                inference_total_sec=inference_total_sec, input_tokens=audit['input_token_count'],
                output_tokens=len(new), peak_gib=peak_gib, parse_error=parse_error,
                invalid_segments=len(invalid), segments=len(segments), raw_response=str(outdir / 'raw_response.txt'))

def main():
    write_hardware()
    d, vmap = manifest('val')
    videos = [v for v in d['videos'] if v.get('split', 'val') == 'val']
    assigned = [v for i, v in enumerate(videos) if i % 8 == worker]
    status('assigned', videos=[int(v['video_id']) for v in assigned])
    # Load DINO once.
    t0 = time.perf_counter()
    dproc = AutoImageProcessor.from_pretrained(DINO_PATH, local_files_only=True)
    dmodel = AutoModel.from_pretrained(DINO_PATH, local_files_only=True).to(device='cuda:0', dtype=torch.float16).eval()
    dmodel.requires_grad_(False)
    dino_load_sec = time.perf_counter() - t0
    atomic_json(events / f'dino_load_gpu{gpu}.json', dict(worker_index=worker, physical_gpu=gpu, pid=pid, load_sec=dino_load_sec, allocated_gib=torch.cuda.memory_allocated()/2**30), exclusive=False)
    bases = {}
    for v in assigned:
        vid = int(v['video_id'])
        status('cold_feature', video_id=vid)
        base = extract_features(v, dproc, dmodel)
        bases[vid] = base
        atomic_json(rows_dir / f'base_gpu{gpu}_vid{vid}.json', base, exclusive=False)
    del dproc, dmodel
    torch.cuda.empty_cache()
    # Load VLM once.
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16, device_map='cuda:0', attn_implementation='sdpa', low_cpu_mem_usage=True).eval()
    model.requires_grad_(False)
    vlm_load_sec = time.perf_counter() - t0
    atomic_json(model_load_path, dict(worker_index=worker, physical_gpu=gpu, pid=pid, load_sec=vlm_load_sec, allocated_gib=torch.cuda.memory_allocated()/2**30, model=MODEL, dtype='bfloat16'), exclusive=False)
    rwv, _, _ = legacy_modules()
    dec = load_functions(ROOT / 'vendor/decode_source.py')
    dec['cv2'] = __import__('cv2')
    for v in assigned:
        vid = int(v['video_id'])
        base = bases[vid]
        for rate in [0.25, 0.125]:
            for method in ['uniform', 'ours']:
                for repetition in [1, 2, 3]:
                    status('warm_inference', video_id=vid, method=method, rate_fps=rate, repetition=repetition)
                    selection = load_features_and_select(v, rate, method)
                    inference = run_vlm(v, selection, repetition, processor, model, rwv, dec)
                    row = dict(video_id=vid, method=method, rate_fps=rate, repetition=repetition,
                               feature_state='warm', candidate_count=base['candidate_count'],
                               dense_backbone_count=selection['dense_backbone_count'],
                               k_budget=selection['k_budget'], actual_k=selection['actual_k'],
                               pool_decode_sec=base['pool_decode_sec'],
                               dino_extract_sec=base['dino_extract_sec'] if method == 'ours' else 0.0,
                               selection_sec=selection['selection_sec'],
                               feature_load_sec=selection['feature_load_sec'],
                               patch_pool_sec=selection['patch_pool_sec'],
                               distance_sec=selection['distance_sec'], tree_sec=selection['tree_sec'],
                               vlm_decode_sec=inference['decode_sec'],
                               processor_sec=inference['processor_sec'],
                               generation_sec=inference['generation_sec'],
                               inference_total_sec=inference['inference_total_sec'],
                               warm_end_to_end_sec=selection['selection_sec'] + inference['inference_total_sec'],
                               cold_end_to_end_sec=(base['pool_decode_sec'] + (base['dino_extract_sec'] if method == 'ours' else 0.0) + selection['selection_sec'] + inference['inference_total_sec']),
                               input_tokens=inference['input_tokens'], output_tokens=inference['output_tokens'],
                               peak_gib=inference['peak_gib'], parse_error=inference['parse_error'],
                               invalid_segments=inference['invalid_segments'])
                    atomic_json(rows_dir / f'row_gpu{gpu}_vid{vid}_{method}_{rate}_{repetition}.json', row, exclusive=False)
    del processor, model
    torch.cuda.empty_cache()
    status('finished')

if __name__ == '__main__':
    main()
