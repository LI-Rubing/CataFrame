import sys,pathlib,json,time,heapq,hashlib,shutil
import numpy as np
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from common import atomic_json,manifest,target_k
from tree_selector import norm,pool_patch,distances
from legacy_selector import rescale,tree as oldtree
from transition_signal import change_signal
OLD=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-uniform-tree-boundary-20261213-r1')
CONFIG=dict(window=3,within_multiplier=2,cross_quantile=.25,top_regions=4,min_regions=2,translation_gain=.02,lambda_penalty=.25,peak_quantile=.90,nms_sec=6,pair_search_sec=6,event_cap_fraction=.25)

def tree(dist,edge,target,lam,locked=(),exhaustive=False):
 n=len(dist);locked=set(locked);nodes={i:dict(id=i,start=i,end=i+1,rep=i,loss=0.,lock=i if i in locked else None) for i in range(n)};traj=[];heap=[];prev={i:i-1 for i in range(n)};nxt={i:i+1 for i in range(n)};prev[0]=None;nxt[n-1]=None;nextid=n
 def candidate(a,b):
  x,y=nodes[a],nodes[b]
  if x['lock'] is not None and y['lock'] is not None:return None
  s,e=x['start'],y['end'];cost=dist[s:e,s:e].sum(0);lock=x['lock'] if x['lock'] is not None else y['lock'];j=lock if lock is not None else s+int(np.argmin(cost));loss=float(cost[j-s]);pen=float(lam*(e-s)*edge[y['start']-1]);z=dict(id=-1,start=s,end=e,rep=j,loss=loss,lock=lock)
  return (loss-x['loss']-y['loss']+pen,s,a,b,pen,z)
 def push(a,b):
  if a is not None and b is not None:
   c=candidate(a,b)
   if c is not None:heapq.heappush(heap,c)
 for i in range(n-1):push(i,i+1)
 while len(nodes)>target:
  if exhaustive:
   ids=sorted(nodes,key=lambda i:nodes[i]['start']);cc=[candidate(a,b) for a,b in zip(ids,ids[1:])];c=min((v for v in cc if v is not None),key=lambda v:(v[0],v[1]))
  else:
   c=heapq.heappop(heap)
   if c[2] not in nodes or c[3] not in nodes or nxt[c[2]]!=c[3]:continue
  gain,_,a,b,pen,z=c;before,after=prev[a],nxt[b];z['id']=nextid;nextid+=1;cidx=z['id'];traj.append(dict(left=a,right=b,incremental_loss=gain,transition_penalty=pen,**z));del nodes[a],nodes[b];nodes[cidx]=z;prev[cidx]=before;nxt[cidx]=after
  if before is not None:nxt[before]=cidx
  if after is not None:prev[after]=cidx
  if not exhaustive:push(before,cidx);push(cidx,after)
 return sorted(nodes.values(),key=lambda z:z['start']),traj

def self_test():
 rng=np.random.default_rng(20261213);count=0
 for n in [2,7,19]:
  a=rng.random((n,n));a=(a+a.T)/2;np.fill_diagonal(a,0)
  for d in [a,np.zeros((n,n)),np.ones((n,n))-np.eye(n)]:
   for lam in [0,.25]:
    for locks in [[],[0],[0,n-1]]:
     for k in sorted({max(1,len(locks)),max(2,n//2),n}):
      if k>n:continue
      edge=rng.random(n-1);assert tree(d,edge,k,lam,locks)==tree(d,edge,k,lam,locks,True);count+=1
 # Persistent step vs isolated flash; feature-only synthetic verification.
 p=np.zeros((15,4,4,2),np.float32);p[...,0]=1;p[7:,...,0]=0;p[7:,...,1]=1
 assert change_signal(p)['raw'][7]>.1
 q=p.copy();q[:]=[1,0];q[7]=[0,1];assert max(change_signal(q)['raw'])<1e-6
 return count

def main():
 import cv2
 cv2.setNumThreads(2);tests=self_test();aud=[];reuses=[]
 for v in manifest('test')[0]['videos']:
  if v.get('split')!='test':continue
  checkpoint=R/'events'/f"PREPARED_vid{v['video_id']}.json"
  if checkpoint.exists():
   checkpoint_data=json.loads(checkpoint.read_text());aud.extend(checkpoint_data['audit']);reuses.extend(checkpoint_data['reuse']);continue
  audit_start,reuse_start=len(aud),len(reuses)
  vid=int(v['video_id']);t0=time.perf_counter();fd=pathlib.Path(f'@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache/test_vid_{vid}');meta=json.loads((fd/'meta.json').read_text());src=np.asarray(meta['frame_indices']);n=len(src);k=target_k(v['duration_sec']);u=np.rint(np.linspace(0,n-1,k)).astype(int);m=k//2
  for method in ['uniform_common1fps','coverage_tree','boundary_tree']:
   hist=next((OLD/'results').glob(f'{method}__test__vid{vid}/attempt_*/prediction.json')).parent;hp=json.loads((hist/'prediction.json').read_text());ia=json.loads((hist/'interface_audit.json').read_text());idx=src[u].tolist() if method=='uniform_common1fps' else json.loads((OLD/'selections'/f'{method}__test__vid{vid}.json').read_text())['frame_indices']
   from common import MODEL,legacy_modules
   assert hp['sampling']['frame_indices']==idx and len(idx)==len(set(idx))==k and hp['actual_k_used']==k and ia['temporal_pairs']==[idx[i:i+2] for i in range(0,k,2)] and hp['model']==MODEL and hp['dtype']=='bfloat16' and hp['do_resize'] is False and ia['processor_resolution']==[256,192] and hp['full_prompt']==legacy_modules()[0]['build_prompt'](v['duration_sec'])
   dst=R/'results'/f'{method}__test__vid{vid}'/hist.name
   if not dst.exists():shutil.copytree(hist,dst)
   reuses.append(dict(method=method,video_id=vid,source=str(hist),prediction_sha256=hashlib.sha256((hist/'prediction.json').read_bytes()).hexdigest(),exact_input_protocol_pass=True))
  tr=json.loads((OLD/'trees'/f'coverage_tree__test__vid{vid}.json').read_text());eligible=np.searchsorted(src,np.asarray(tr['dense_source_pairs']));assert np.array_equal(src[eligible],tr['dense_source_pairs']);apos=np.searchsorted(src,np.asarray(tr['anchor_source_pairs']).ravel());f=m-len(apos)//2
  cls=norm(np.load(fd/'dino_cls.npy').astype(np.float32));raw=np.load(fd/'dino_patch.npy',mmap_mode='r');patch=pool_patch(raw);dist,_,_=distances(cls,patch,eligible.ravel());dist,scale=rescale(dist,~np.eye(len(dist),dtype=bool))
  # Verify new lambda0/no-lock implementation matches the historical baseline.
  baseline,_=tree(dist,np.zeros(len(dist)-1),f,0);assert [x['rep'] for x in baseline]==tr['selected_leafs']
  z=change_signal(patch,align=True);s,ss=rescale(z['raw']);tm=src/v['fps'];centers=eligible.mean(1);edge=np.asarray([float(np.max(s[int(np.floor(a)):int(np.ceil(b))+1])) for a,b in zip(centers,centers[1:])]);ep=tm[eligible]
  # Source-pixel sharpness, no GT or downstream call.
  # Same source candidates, resize and JPEG80/4:2:0 pixel representation as historical cache.
  import io
  from PIL import Image
  from common import load_functions
  dec=load_functions(R/'vendor/decode_source.py');dec['cv2']=cv2
  wanted=src[eligible.ravel()].tolist();frames,decode_info=dec['decode_specific_frames'](v['video_path'],wanted,max_pixels=50176)
  assert decode_info['frame_indices']==wanted and decode_info['resized_resolution']==[256,192]
  sharp={}
  for source,frame in zip(wanted,frames):
   buf=io.BytesIO();Image.fromarray(frame).save(buf,format='JPEG',quality=80,subsampling=2)
   im=cv2.imdecode(np.frombuffer(buf.getvalue(),np.uint8),cv2.IMREAD_GRAYSCALE);sharp[source]=float(cv2.Laplacian(im,cv2.CV_64F).var())
  clarity=[min(sharp[int(src[a])],sharp[int(src[b])]) for a,b in eligible]
  del frames
  clarity=np.asarray(clarity);positive=s[s>0];thr=float(np.quantile(positive,.9)) if len(positive) else np.inf
  peaks=[t for t in range(1,n-1) if s[t]>=thr and s[t]>s[t-1] and s[t]>=s[t+1]];events=[];locks=set()
  for t in sorted(peaks,key=lambda t:(-s[t],t)):
   if len(events)>=f//4:break
   if any(abs(tm[t]-e['time_sec'])<6 for e in events):continue
   left=[i for i in range(len(ep)) if ep[i,1]<tm[t] and tm[t]-ep[i,1]<=6 and i not in locks];right=[i for i in range(len(ep)) if ep[i,0]>=tm[t] and ep[i,0]-tm[t]<=6 and i not in locks]
   if not left or not right:continue
   a=min(left,key=lambda i:(-clarity[i],tm[t]-ep[i,1],i));b=min(right,key=lambda i:(-clarity[i],ep[i,0]-tm[t],i));locks.update([a,b]);events.append(dict(pool_position=t,time_sec=float(tm[t]),score=float(s[t]),before_leaf=a,after_leaf=b,before_clarity=float(clarity[a]),after_clarity=float(clarity[b])))
  sigsec=time.perf_counter()-t0
  for method,lam,keep in [('transition_penalty',.25,False),('transition_retain',0,True),('transition_both',.25,True)]:
   t1=time.perf_counter();cut,traj=tree(dist,edge,f,lam,locks if keep else []);leafs=[x['rep'] for x in cut];out=np.sort(np.concatenate([apos,eligible[leafs].ravel()]));idx=src[out].tolist();ts=(src[out]/v['fps']).tolist();assert len(idx)==len(set(idx))==k and set(src[apos])<=set(idx)
   assert sorted(tr['anchor_source_pairs']+src[eligible[leafs]].tolist())==[idx[i:i+2] for i in range(0,k,2)]
   if keep:assert locks<=set(leafs)
   rec=dict(schema_version='transition_tree_v4_r1',method=method,split='test',video_id=vid,k_budget=k,actual_k=k,frame_indices=idx,timestamps_sec=ts,oracle_diagnostic=False,selection_read_gt=False);sp=R/'selections'/f'{method}__test__vid{vid}.json';atomic_json(sp,rec)
   # Exact-input duplicate output reuse is valid even between new ablation arms.
   reused=None
   for pr in (R/'results').glob(f'*__test__vid{vid}/attempt_*/prediction.json'):
    hp=json.loads(pr.read_text())
    if hp['sampling']['frame_indices']==idx:
     dst=R/'results'/f'{method}__test__vid{vid}'/'attempt_01';shutil.copytree(pr.parent,dst);hp.update(method=method,job_id=f'{method}__test__vid{vid}',selection_sha256=hashlib.sha256(sp.read_bytes()).hexdigest(),selection_path=str(sp),reuse_source=str(pr));atomic_json(dst/'prediction.json',hp,exclusive=False);reused=str(pr);break
   atomic_json(R/'jobs'/f'infer__test__vid{vid:04d}__{method}.json',dict(job_id=f'{method}__test__vid{vid}',phase='infer_test',split='test',video_id=vid,method=method,selection_path=str(sp)))
   atomic_json(R/'trees'/f'{method}__test__vid{vid}.json',dict(anchor_source_pairs=tr['anchor_source_pairs'],dense_source_pairs=tr['dense_source_pairs'],selected_leafs=leafs,cut=cut,trajectory=traj,transition_events=events,locked_leafs=sorted(locks) if keep else [],raw_signal=z['raw'].tolist(),normalized_signal=s.tolist(),translation_gain=z['translation_gain'].tolist(),edge_signal=edge.tolist()))
   aud.append(dict(method=method,video_id=vid,actual_k=k,exact_k_unique_sorted=True,anchors_preserved=True,pairs_preserved=True,locked_pairs=len(locks) if keep else 0,selection_sec=sigsec+time.perf_counter()-t1,feature_cache_bytes=sum((fd/x).stat().st_size for x in ['dino_cls.npy','dino_patch.npy']),max_gap_sec=float(np.max(np.diff(ts))),reuse_source=reused));print(method,vid,k,'locks',len(locks) if keep else 0,'reuse',bool(reused),flush=True)
  atomic_json(checkpoint,dict(audit=aud[audit_start:],reuse=reuses[reuse_start:]))
 atomic_json(R/'audit/SELECTION_AUDIT.json',aud);atomic_json(R/'audit/REUSE_AUDIT.json',reuses)
 names=['METHOD_SPEC.md','selector_test.py','frozen_selector.py','transition_signal.py','legacy_selector.py','tree_selector.py','common.py','inference_worker.py','evaluate.py','manifests/test91_manifest.json']
 atomic_json(R/'events/FREEZE.json',dict(time=time.time(),config=CONFIG,cpu_tests=tests,source_hashes={x:hashlib.sha256((R/x).read_bytes()).hexdigest() for x in names},selection_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (R/'selections').glob('*.json')},reads_gt=False,reads_downstream_for_selection=False,downstream_read_only_for_exact_input_reuse=True,test_jobs=273,no_val_jobs=True,user_overrides_val_gate=True));print('FREEZE_PASS',tests,flush=True)
if __name__=='__main__':main()
