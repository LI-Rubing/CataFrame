#!/usr/bin/env python3
"""Frozen val scientific functions; test selection never reads GT or downstream scores."""
import pathlib,sys,json,time,hashlib
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,target_k,atomic_json
from tree_selector import norm,pool_patch,distances,build_tree
FEATURE=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')
def main():
 audit=[];videos=[x for x in manifest('test')[0]['videos'] if x.get('split','test')=='test']
 assert len(videos)==91
 srcfreeze=json.loads((ROOT/'audit/VAL_SOURCE_FREEZE.json').read_text())
 for f in ['tree_selector.py','common.py','inference_worker.py','evaluate.py']:
  assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==srcfreeze['source_hashes'][f],f
 for v in videos:
  vid=int(v['video_id']);fd=FEATURE/f'test_vid_{vid}';t0=time.perf_counter()
  meta=json.loads((fd/'meta.json').read_text());assert (fd/'VISUAL_READY.json').exists()
  assert meta['duration_sec']==v['duration_sec'] and meta['native_fps']==v['fps'] and meta['native_total_frames']==v['n_frames']
  cls=norm(np.load(fd/'dino_cls.npy').astype(np.float32));raw=np.load(fd/'dino_patch.npy',mmap_mode='r');patch=pool_patch(raw)
  n=len(cls);k=target_k(meta['duration_sec']);src=np.asarray(meta['frame_indices']);u=np.rint(np.linspace(0,n-1,k)).astype(int)
  assert len(u)==len(set(u))==k and k%2==0
  fullidx=src[u].tolist();pairs=max(1,round((k//2)*.75));kk=2*pairs
  dist,_,_=distances(cls,patch,u);cuts,traj=build_tree(dist,{pairs});cut=cuts[pairs]
  assert len(cut)==pairs and cut[0]['start']==0 and cut[-1]['end']==k//2
  assert all(a['end']==b['start'] for a,b in zip(cut,cut[1:]))
  treepos=np.asarray([x for node in cut for x in u[2*node['rep']:2*node['rep']+2]])
  evenleaves=np.rint(np.linspace(0,k//2-1,pairs)).astype(int)
  pairpos=np.asarray([x for leaf in evenleaves for x in u[2*leaf:2*leaf+2]])
  controls=np.rint(np.linspace(0,n-1,kk)).astype(int)
  selection_sec=time.perf_counter()-t0
  record=dict(video_id=vid,full_k=k,target_k=kk,actual_k=kk,candidate_count=n,full_uniform_indices=fullidx,source_time_rule='source_frame/native_fps',candidate_meta_sha256=hashlib.sha256((fd/'meta.json').read_bytes()).hexdigest(),selection_sec=selection_sec,raw_patch_shape=list(raw.shape),pooled_patch_shape=list(patch.shape),methods={})
  tp=ROOT/'trees'/f'vid{vid}.json'
  if not tp.exists():atomic_json(tp,dict(video_id=vid,full_uniform_positions=u.tolist(),source_frame_indices=fullidx,leaf_count=k//2,trajectory=traj,cut=cut,feature_hashes={f:hashlib.sha256((fd/f).read_bytes()).hexdigest() for f in ['dino_cls.npy','dino_patch.npy']}))
  for method,pos in [('tree75',treepos),('uniform75',controls),('uniform_pair75',pairpos)]:
   idx=src[pos].tolist();ts=[x/v['fps'] for x in idx]
   assert len(idx)==len(set(idx))==kk and idx==sorted(idx)
   paircheck=True
   if method!='uniform75':
    leafs=[node['rep'] for node in cut] if method=='tree75' else evenleaves
    paircheck=all(idx[2*j:2*j+2]==fullidx[2*int(leaf):2*int(leaf)+2] for j,leaf in enumerate(leafs))
    assert paircheck
   rec=dict(schema_version='uniform_tree_test91_v1',video_id=vid,split='test',method=method,k_budget=kk,actual_k=kk,frame_indices=idx,timestamps_sec=ts,oracle_diagnostic=False,selection_read_gt=False)
   sp=ROOT/'selections'/f'{method}__test__vid{vid}.json'
   if sp.exists():assert json.loads(sp.read_text())==rec
   else:atomic_json(sp,rec)
   jp=ROOT/'jobs'/f'infer__test__vid{vid:04d}__{method}.json'
   job=dict(job_id=f'{method}__test__vid{vid}',phase='infer_test',split='test',video_id=vid,method=method,selection_path=str(sp))
   if not jp.exists():atomic_json(jp,job)
   record['methods'][method]=dict(actual_k=kk,unique_sorted=True,pair_members_and_span_and_mean_timestamp_unchanged=paircheck if method!='uniform75' else None,span_coverage='all original leaves partitioned; only medoid evidence retained' if method=='tree75' else None,max_timestamp_gap_sec=float(np.max(np.diff(ts))),first_sec=ts[0],last_sec=ts[-1],selection_sha256=hashlib.sha256(sp.read_bytes()).hexdigest(),select_sec=selection_sec if method=='tree75' else 0.)
  audit.append(record)
  print(json.dumps(dict(video_id=vid,full_k=k,compressed_k=kk,selection_sec=selection_sec)),flush=True)
 atomic_json(ROOT/'audit/SELECTION_AUDIT.json',audit,exclusive=False)
 files=['METHOD_SPEC.md','METHOD_SPEC_VAL.md','PROTOCOL.json','tree_selector.py','select_test.py','common.py','inference_worker.py','evaluate.py','manifests/test91_manifest.json']
 freeze=dict(version='uniform_pair_tree_v1_test91',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),candidate='tree75',frozen_before_new_test_inference=True,video_count=91,new_jobs=273,val_source_unchanged=True,source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},selection_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'selections').glob('*.json')},reads_gt=False,reads_downstream=False)
 atomic_json(ROOT/'events/TEST_FREEZE.json',freeze,exclusive=False)
 print('SELECTION_AUDIT_PASS',len(audit),'new_jobs',273,flush=True)
if __name__=='__main__':main()
