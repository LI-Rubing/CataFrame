#!/usr/bin/env python3
import pathlib,sys,json,time,hashlib,shutil
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,atomic_json,target_k
FEATURE=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')
OLD=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1')
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def pool_patch(raw):
 n,h,w,d=raw.shape
 assert (h,w)==(16,16)
 out=norm(np.asarray(raw,dtype=np.float32).reshape(n,4,4,4,4,d).mean(axis=(2,4)))
 assert out.shape==(n,4,4,d)
 return out

def distances(cls,patch,pos):
 # input pairs stay intact: first-first and second-second correspondence
 g=norm(cls[pos]).reshape(-1,2,cls.shape[-1]);p=patch[pos].reshape(-1,2,16,patch.shape[-1])
 dg=np.zeros((len(g),len(g)),dtype=np.float64);dp=dg.copy()
 for t in range(2):
  dg+=np.clip((1-g[:,t]@g[:,t].T)/2,0,1)/2
  c=np.einsum('ird,jrd->ijr',p[:,t],p[:,t],optimize=True)
  v=np.clip((1-c)/2,0,1)
  dp+=(.5*np.median(v,axis=-1)+.5*np.quantile(v,.9,axis=-1))/2
 out=.5*dg+.5*dp;np.fill_diagonal(out,0)
 return out,dg,dp

def build_tree(dist,targets):
 n=len(dist);nodes=[dict(id=i,start=i,end=i+1,rep=i,loss=0.) for i in range(n)]
 traj=[];cuts={};nextid=n
 def union(a,b):
  s,e=a['start'],b['end'];cost=dist[s:e,s:e].sum(axis=0);j=int(np.argmin(cost))
  return dict(id=-1,start=s,end=e,rep=s+j,loss=float(cost[j]))
 while True:
  if len(nodes) in targets:cuts[len(nodes)]=[dict(x) for x in nodes]
  if len(nodes)==1:break
  candidates=[]
  for i in range(len(nodes)-1):
   z=union(nodes[i],nodes[i+1]);gain=z['loss']-nodes[i]['loss']-nodes[i+1]['loss']
   candidates.append((gain,i,z))
  gain,i,z=min(candidates,key=lambda x:(x[0],x[1]));z['id']=nextid;nextid+=1
  traj.append(dict(left=nodes[i]['id'],right=nodes[i+1]['id'],incremental_loss=float(gain),**z))
  nodes[i:i+2]=[z]
 return cuts,traj

def main():
 audit=[];d,_=manifest('val')
 for video in d['videos']:
  vid=int(video['video_id']);t0=time.perf_counter();fd=FEATURE/f'val_vid_{vid}';meta=json.loads((fd/'meta.json').read_text())
  cls=norm(np.load(fd/'dino_cls.npy').astype(np.float32));raw=np.load(fd/'dino_patch.npy',mmap_mode='r');patch=pool_patch(raw)
  k=target_k(meta['duration_sec']);n=len(cls);u=np.rint(np.linspace(0,n-1,k)).astype(int);assert len(set(u))==k
  src=np.asarray(meta['frame_indices']);full_idx=src[u].tolist()
  hist=OLD/'results'/f'uniform_common1fps__val__vid{vid}'/'attempt_01';hp=json.loads((hist/'prediction.json').read_text())
  assert hp['sampling']['frame_indices']==full_idx and hp['actual_k_used']==k
  assert hp['prompt_version']=='whole_video_rel4_v2_20261212' and hp['dtype']=='bfloat16' and hp['do_resize'] is False
  expected_prompt=__import__('common').legacy_modules()[0]['build_prompt'](video['duration_sec'])
  assert (hist/'prompt.txt').read_text()==expected_prompt==hp['full_prompt']
  ia=json.loads((hist/'interface_audit.json').read_text());assert ia['video_grid_thw']==[[k//2,12,16]]
  dest=ROOT/'results'/f'uniform_common1fps__val__vid{vid}'/'attempt_01';dest.mkdir(parents=True,exist_ok=False)
  hp['reuse_audit']=dict(source=str(hist),exact_ordered_frames=True,prompt_exact=True,processor_grid_exact=True,protocol='same unmodified common.py/inference_worker.py',model_input_recomputed=False)
  atomic_json(dest/'prediction.json',hp)
  for name in ['prompt.txt','raw_response.txt','interface_audit.json']:shutil.copy2(hist/name,dest/name)
  dist,dg,dp=distances(cls,patch,u)
  targets={p:max(1,round((k//2)*p/100)) for p in (75,50)}
  cuts,traj=build_tree(dist,set(targets.values()))
  atomic_json(ROOT/'trees'/f'vid{vid}.json',dict(full_uniform_positions=u.tolist(),source_frame_indices=full_idx,leaf_count=k//2,trajectory=traj,cuts=cuts,patch_shape=list(raw.shape),pooled_shape=list(patch.shape),cache_feature_hashes={f:hashlib.sha256((fd/f).read_bytes()).hexdigest() for f in ['dino_cls.npy','dino_patch.npy']}))
  selection_sec=time.perf_counter()-t0
  for pct,pairs in targets.items():
   for typ in ['tree','uniform']:
    method=f'{typ}{pct}';kk=2*pairs
    if typ=='tree':
     leaves=[x['rep'] for x in cuts[pairs]];pos=np.asarray([x for l in leaves for x in u[2*l:2*l+2]])
     assert all(src[pos[2*j:2*j+2]].tolist()==full_idx[2*l:2*l+2] for j,l in enumerate(leaves))
    else:pos=np.rint(np.linspace(0,n-1,kk)).astype(int)
    idx=src[pos].tolist();ts=[x/meta['native_fps'] for x in idx]
    assert len(idx)==len(set(idx))==kk and idx==sorted(idx)
    rec=dict(schema_version='uniform_tree_v1',method=method,split='val',video_id=vid,k_budget=kk,actual_k=kk,frame_indices=idx,timestamps_sec=ts,oracle_diagnostic=False,selection_read_gt=False)
    sp=ROOT/'selections'/f'{method}__val__vid{vid}.json';atomic_json(sp,rec)
    job=dict(job_id=f'{method}__val__vid{vid}',phase='infer_val',split='val',video_id=vid,method=method,selection_path=str(sp))
    atomic_json(ROOT/'jobs'/f'infer__val__vid{vid:04d}__{method}.json',job)
    row=dict(video_id=vid,method=method,original_k=k,actual_k=kk,ratio=kk/k,unique_sorted=True,original_temporal_pairs_preserved=(typ=='tree'),max_timestamp_gap_sec=float(np.max(np.diff(ts))),first_sec=ts[0],last_sec=ts[-1],full_duration_sec=meta['duration_sec'],select_sec=selection_sec if typ=='tree' else 0.,selection_sha256=hashlib.sha256(sp.read_bytes()).hexdigest())
    audit.append(row)
  print(json.dumps(dict(video_id=vid,full_k=k,tree75_k=targets[75]*2,tree50_k=targets[50]*2,select_sec=selection_sec,patch_shape=list(patch.shape))),flush=True)
 atomic_json(ROOT/'audit/SELECTION_AUDIT.json',audit)
 files=['METHOD_SPEC.md','PROTOCOL.json','tree_selector.py','common.py','inference_worker.py','evaluate.py']
 atomic_json(ROOT/'events/VAL_FREEZE.json',dict(frozen_before_inference=True,source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},selection_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'selections').glob('*.json')},jobs=len(audit),reads_gt=False,reads_downstream=False))
if __name__=='__main__':main()
