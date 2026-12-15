#!/usr/bin/env python3
"""Post-pilot attribution control; no changes to frozen tree/budgets."""
import json,pathlib,sys,hashlib
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,atomic_json,manifest
rows=[]
for v in manifest('val')[0]['videos']:
 vid=v['video_id'];tree=json.loads((ROOT/'trees'/f'vid{vid}.json').read_text());idx=np.asarray(tree['source_frame_indices']);n=len(idx)//2
 for pct in [75,50]:
  pairs=max(1,round(n*pct/100));chosen=np.rint(np.linspace(0,n-1,pairs)).astype(int);picked=np.array([i for j in chosen for i in idx[2*j:2*j+2]]).tolist()
  method=f'uniform_pair{pct}';k=len(picked);assert k==2*pairs==len(set(picked))
  r=dict(schema_version='uniform_tree_pair_control_v1',method=method,split='val',video_id=vid,k_budget=k,actual_k=k,frame_indices=picked,timestamps_sec=[x/v['fps'] for x in picked],oracle_diagnostic=False,selection_read_gt=False)
  sp=ROOT/'selections'/f'{method}__val__vid{vid}.json';atomic_json(sp,r)
  atomic_json(ROOT/'jobs'/f'infer__val__vid{vid:04d}__{method}.json',dict(job_id=f'{method}__val__vid{vid}',phase='infer_val',split='val',video_id=vid,method=method,selection_path=str(sp)))
  ts=r['timestamps_sec'];rows.append(dict(video_id=vid,method=method,original_k=len(idx),actual_k=k,ratio=k/len(idx),unique_sorted=True,original_temporal_pairs_preserved=True,max_timestamp_gap_sec=float(np.max(np.diff(ts))),first_sec=ts[0],last_sec=ts[-1],full_duration_sec=v['duration_sec'],select_sec=0.,selection_sha256=hashlib.sha256(sp.read_bytes()).hexdigest()))
atomic_json(ROOT/'audit/PAIR_CONTROLS.json',rows)
atomic_json(ROOT/'events/PAIR_CONTROL_FREEZE.json',dict(added_after_first_pilot=True,purpose='separate tree compression from temporal-pair-preserving thinning',tree_parameters_unchanged=True,control='evenly spaced original Uniform pair ranks',source_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),selection_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'selections').glob('uniform_pair*.json')},new_jobs=len(rows),test_run=False))
print('PAIR CONTROLS FROZEN',len(rows))
