#!/usr/bin/env python3
import pathlib,sys,json,heapq,time,hashlib,shutil
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,target_k,atomic_json,legacy_modules,MODEL
from tree_selector import norm,pool_patch,distances
FEATURE=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')
OLD=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1')
CONFIG=dict(dense_multiplier=4,anchor_stride=2,boundary_lambda=.25,normalization_quantile=.95,global_weight=.5,local_weight=.5)

def rescale(a,mask=None):
    x=a[mask] if mask is not None else a.ravel();x=x[x>0];scale=float(np.quantile(x,.95)) if len(x) else 1.
    return np.clip(a/scale,0,1),scale

def signal(cls,patch,pos):
    a,b=pos[::2],pos[1::2]
    g=np.clip((1-np.sum(cls[a]*cls[b],axis=-1))/2,0,1)
    p=patch.reshape(len(patch),16,-1);d=np.clip((1-np.sum(p[a]*p[b],axis=-1))/2,0,1)
    return .5*g+.5*(.5*np.median(d,axis=-1)+.5*np.quantile(d,.9,axis=-1))

def tree(dist,boundary,target,lam,exhaustive=False):
    n=len(dist);nodes={i:dict(id=i,start=i,end=i+1,rep=i,loss=float(lam*(1-boundary[i]))) for i in range(n)}
    prev={i:i-1 for i in range(n)};nxt={i:i+1 for i in range(n)};prev[0]=None;nxt[n-1]=None
    heap=[];traj=[];nextid=n
    def candidate(a,b):
        s,e=nodes[a]['start'],nodes[b]['end'];cost=dist[s:e,s:e].sum(axis=0)+lam*(e-s)*(1-boundary[s:e]);j=int(np.argmin(cost))
        z=dict(id=-1,start=s,end=e,rep=s+j,loss=float(cost[j]));gain=z['loss']-nodes[a]['loss']-nodes[b]['loss']
        return gain,s,a,b,z
    def edge(a,b):
        if a is not None and b is not None:heapq.heappush(heap,candidate(a,b))
    for i in range(n-1):edge(i,i+1)
    while len(nodes)>target:
        if exhaustive:
            ids=sorted(nodes,key=lambda i:nodes[i]['start']);gain,_,a,b,z=min((candidate(a,b) for a,b in zip(ids,ids[1:])),key=lambda x:(x[0],x[1]))
        else:
            gain,_,a,b,z=heapq.heappop(heap)
            if a not in nodes or b not in nodes or nxt[a]!=b:continue
        before,after=prev[a],nxt[b];z['id']=nextid;nextid+=1;c=z['id'];traj.append(dict(left=a,right=b,incremental_loss=float(gain),**z))
        del nodes[a],nodes[b];nodes[c]=z;prev[c]=before;nxt[c]=after
        if before is not None:nxt[before]=c
        if after is not None:prev[after]=c
        if not exhaustive:edge(before,c);edge(c,after)
    return sorted(nodes.values(),key=lambda z:z['start']),traj

def self_test():
    rng=np.random.default_rng(20261213);count=0
    for n in [2,7,19]:
        d=rng.random((n,n));d=(d+d.T)/2;np.fill_diagonal(d,0)
        for dist in [d,np.zeros((n,n)),np.ones((n,n))-np.eye(n)]:
            for b in [rng.random(n),np.zeros(n)]:
                for lam in [0.,.25]:
                    for k in sorted({1,max(1,n//2),n}):
                        assert tree(dist,b,k,lam)==tree(dist,b,k,lam,True)
                        count+=1
    return count

def reuse(split,v,meta,u):
    vid=int(v['video_id']);src=np.asarray(meta['frame_indices']);idx=src[u].tolist();k=len(idx);ts=[i/v['fps'] for i in idx]
    hist=OLD/'results'/f'uniform_common1fps__{split}__vid{vid}'/'attempt_01';hp=json.loads((hist/'prediction.json').read_text());a=json.loads((hist/'interface_audit.json').read_text())
    prompt=legacy_modules()[0]['build_prompt'](v['duration_sec'])
    checks=dict(frames=hp['sampling']['frame_indices']==idx,timestamps=a['original_frame_timestamps_sec']==ts,
      prompt=hp['full_prompt']==prompt==(hist/'prompt.txt').read_text(),model=hp['model']==MODEL,dtype=hp['dtype']=='bfloat16',
      resize=hp['do_resize'] is False,resolution=a['processor_resolution']==[256,192],grid=a['video_grid_thw']==[[k//2,12,16]],
      pairs=a['temporal_pairs']==[idx[i:i+2] for i in range(0,k,2)],video=hp['video_sha256']==v['sha256'])
    assert all(checks.values()),(split,vid,checks)
    dest=ROOT/'results'/f'uniform_common1fps__{split}__vid{vid}'/'attempt_01'
    if not dest.exists():shutil.copytree(hist,dest)
    return dict(split=split,video_id=vid,checks=checks,source=str(hist))

def main():
    tests=self_test();audits=[];reuses=[]
    for split in ['val','test']:
      for v in manifest(split)[0]['videos']:
        if v.get('split',split)!=split:continue
        vid=int(v['video_id']);t0=time.perf_counter();fd=FEATURE/f'{split}_vid_{vid}';meta=json.loads((fd/'meta.json').read_text());assert (fd/'VISUAL_READY.json').exists()
        src=np.asarray(meta['frame_indices']);n=len(src);k=target_k(v['duration_sec']);m=k//2;u=np.rint(np.linspace(0,n-1,k)).astype(int);reuses.append(reuse(split,v,meta,u))
        anchors=sorted(set(range(0,m,2))|{m-1});apos=np.asarray([p for i in anchors for p in u[2*i:2*i+2]]);protected=set(src[apos].tolist());f=m-len(anchors)
        nc=min(n,4*k);nc-=nc%2;backbone=np.rint(np.linspace(0,n-1,nc)).astype(int).reshape(-1,2)
        anchor_intervals=[src[u[2*i:2*i+2]].tolist() for i in anchors]
        eligible=np.asarray([p for p in backbone if all(src[p[1]]<a or src[p[0]]>z for a,z in anchor_intervals)],dtype=int);pos=eligible.ravel();assert len(eligible)>=f>0
        cls=norm(np.load(fd/'dino_cls.npy').astype(np.float32));raw=np.load(fd/'dino_patch.npy',mmap_mode='r');patch=pool_patch(raw)
        dist,_,_=distances(cls,patch,pos);dist,ds=rescale(dist,~np.eye(len(dist),dtype=bool));b_raw=signal(cls,patch,pos);b,bs=rescale(b_raw)
        signal_sec=time.perf_counter()-t0
        for method,lam in [('coverage_tree',0.),('boundary_tree',.25)]:
            t1=time.perf_counter();cut,traj=tree(dist,b,f,lam);leafs=[node['rep'] for node in cut];selected=eligible[leafs].ravel();out=np.sort(np.concatenate([apos,selected]));idx=src[out].tolist();ts=[i/v['fps'] for i in idx]
            assert len(idx)==len(set(idx))==k and idx==sorted(idx) and protected<=set(idx)
            pairs=[idx[i:i+2] for i in range(0,k,2)]
            original_pairs=[src[u[2*i:2*i+2]].tolist() for i in anchors];dense_pairs=[src[eligible[l]].tolist() for l in leafs]
            # Sorting must not interleave a flexible pair with a protected pair.
            assert sorted(original_pairs+dense_pairs,key=lambda x:x[0])==pairs,(split,vid,method,'temporal-pair interleave')
            rec=dict(schema_version='uniform_boundary_tree_v3',method=method,split=split,video_id=vid,k_budget=k,actual_k=k,frame_indices=idx,timestamps_sec=ts,oracle_diagnostic=False,selection_read_gt=False)
            sp=ROOT/'selections'/f'{method}__{split}__vid{vid}.json';atomic_json(sp,rec)
            atomic_json(ROOT/'jobs'/f'infer__{split}__vid{vid:04d}__{method}.json',dict(job_id=f'{method}__{split}__vid{vid}',phase=f'infer_{split}',split=split,video_id=vid,method=method,selection_path=str(sp)))
            atomic_json(ROOT/'trees'/f'{method}__{split}__vid{vid}.json',dict(anchor_leaf_indices=anchors,anchor_source_pairs=original_pairs,dense_source_pairs=src[eligible].tolist(),boundary_raw=b_raw.tolist(),boundary_normalized=b.tolist(),distance_scale=ds,boundary_scale=bs,cut=cut,trajectory=traj,selected_leafs=leafs))
            audits.append(dict(split=split,video_id=vid,method=method,pool_count=n,dense_count=nc,eligible_pairs=len(eligible),anchor_pairs=len(anchors),flex_pairs=f,actual_k=k,uniform_k=k,max_gap_sec=float(max(np.diff(ts))),uniform_max_gap_sec=float(max(np.diff(src[u]/v['fps']))),pair_span_mean_sec=float(np.mean(np.diff(np.asarray(ts).reshape(-1,2),axis=1))),pair_preserved_after_sort=True,selection_sec=signal_sec+time.perf_counter()-t1,selected_change_mean=float(b[leafs].mean()),all_change_mean=float(b.mean()),unique_sorted_exact_k=True,source_meta_sha256=hashlib.sha256((fd/'meta.json').read_bytes()).hexdigest()))
        print(json.dumps(dict(split=split,video_id=vid,k=k,dense=nc,anchors=len(anchors),flex=f,done=len(audits))),flush=True)
    atomic_json(ROOT/'audit/SELECTION_AUDIT.json',audits);atomic_json(ROOT/'audit/UNIFORM_REUSE.json',dict(all_pass=True,rows=reuses))
    names=['METHOD_SPEC.md','selector.py','tree_selector.py','common.py','inference_worker.py','evaluate.py','manifests/val10_manifest.json','manifests/test91_manifest.json']
    atomic_json(ROOT/'events/FREEZE.json',dict(time=time.time(),config=CONFIG,cpu_tests=tests,val_new_jobs=20,test_new_jobs=182,reused=101,source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in names},selection_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'selections').glob('*.json')},reads_gt=False,reads_downstream=False))
    print('ALL_SELECTION_AUDIT_PASS',tests,'self tests',flush=True)
if __name__=='__main__':main()
