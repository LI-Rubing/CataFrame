#!/usr/bin/env python3
import pathlib,sys,json,time,hashlib,heapq,shutil
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,target_k,atomic_json,legacy_modules,MODEL
from tree_selector import norm,pool_patch,distances,build_tree
FEATURE=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')
OLD=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-uniform-tree-20261213-r1')

def heap_tree(dist,target):
    n=len(dist);nodes={i:dict(id=i,start=i,end=i+1,rep=i,loss=0.) for i in range(n)}
    prev={i:i-1 for i in range(n)};nxt={i:i+1 for i in range(n)}
    prev[0]=None;nxt[n-1]=None;heap=[];trajectory=[];nextid=n
    def edge(a,b):
        if a is None or b is None:return
        s,e=nodes[a]['start'],nodes[b]['end'];cost=dist[s:e,s:e].sum(axis=0);j=int(np.argmin(cost))
        z=dict(id=-1,start=s,end=e,rep=s+j,loss=float(cost[j]))
        gain=z['loss']-nodes[a]['loss']-nodes[b]['loss']
        heapq.heappush(heap,(gain,s,a,b,z))
    for i in range(n-1):edge(i,i+1)
    while len(nodes)>target:
        gain,_,a,b,z=heapq.heappop(heap)
        if a not in nodes or b not in nodes or nxt[a]!=b:continue
        before,after=prev[a],nxt[b];z['id']=nextid;nextid+=1;c=z['id']
        trajectory.append(dict(left=a,right=b,incremental_loss=float(gain),**z))
        del nodes[a],nodes[b];nodes[c]=z;prev[c]=before;nxt[c]=after
        if before is not None:nxt[before]=c
        if after is not None:prev[after]=c
        edge(before,c);edge(c,after)
    return sorted(nodes.values(),key=lambda z:z['start']),trajectory

def self_test():
    rng=np.random.default_rng(20261213);count=0
    for n in [2,3,8,23]:
        x=rng.random((n,n));x=(x+x.T)/2;np.fill_diagonal(x,0)
        for d in [x,np.zeros((n,n)),np.ones((n,n))-np.eye(n)]:
            for k in sorted({1,max(1,n//2),n}):
                cut,traj=heap_tree(d,k);ref,rt=build_tree(d,{k})
                assert cut==ref[k] and traj==rt[:n-k],(n,k)
                count+=1
    return count

def main():
    tests=self_test();audits=[];reuse=[]
    for v in manifest('val')[0]['videos']:
        vid=int(v['video_id']);fd=FEATURE/f'val_vid_{vid}';meta=json.loads((fd/'meta.json').read_text())
        cls=norm(np.load(fd/'dino_cls.npy').astype(np.float32));raw=np.load(fd/'dino_patch.npy',mmap_mode='r');patch=pool_patch(raw)
        src=np.asarray(meta['frame_indices']);n=len(src);k=target_k(v['duration_sec']);u=np.rint(np.linspace(0,n-1,k)).astype(int)
        hist=OLD/'results'/f'uniform_common1fps__val__vid{vid}'/'attempt_01'
        hp=json.loads((hist/'prediction.json').read_text());ia=json.loads((hist/'interface_audit.json').read_text())
        prompt=legacy_modules()[0]['build_prompt'](v['duration_sec']);indices=src[u].tolist();ts=[i/v['fps'] for i in indices]
        checks=dict(frames=hp['sampling']['frame_indices']==indices,timestamps=ia['original_frame_timestamps_sec']==ts,
          prompt=(hist/'prompt.txt').read_text()==prompt==hp['full_prompt'],model=hp['model']==MODEL,
          dtype=hp['dtype']=='bfloat16',resolution=hp['do_resize'] is False and ia['processor_resolution']==[256,192],
          grid=ia['video_grid_thw']==[[k//2,12,16]],video=hp['video_sha256']==v['sha256'])
        assert all(checks.values()),(vid,checks)
        dest=ROOT/'results'/f'uniform_common1fps__val__vid{vid}'/'attempt_01'
        if not dest.exists():shutil.copytree(hist,dest)
        reuse.append(dict(video_id=vid,checks=checks,source=str(hist)))
        for multiplier in [2,4]:
            method=f'tree_dense{multiplier}';t0=time.perf_counter();nc=min(n,multiplier*k);nc-=nc%2
            pos=np.rint(np.linspace(0,n-1,nc)).astype(int);dist,dg,dp=distances(cls,patch,pos)
            cut,trajectory=heap_tree(dist,k//2)
            out=np.asarray([j for node in cut for j in pos[2*node['rep']:2*node['rep']+2]])
            idx=src[out].tolist();ts=[i/v['fps'] for i in idx];spans=np.diff(np.asarray(ts).reshape(-1,2),axis=1).ravel()
            assert len(idx)==len(set(idx))==k and idx==sorted(idx)
            assert cut[0]['start']==0 and cut[-1]['end']==nc//2 and all(a['end']==b['start'] for a,b in zip(cut,cut[1:]))
            selection_sec=time.perf_counter()-t0
            rec=dict(schema_version='dense_pair_tree_v2',method=method,split='val',video_id=vid,k_budget=k,actual_k=k,
                     frame_indices=idx,timestamps_sec=ts,oracle_diagnostic=False,selection_read_gt=False)
            sp=ROOT/'selections'/f'{method}__val__vid{vid}.json';atomic_json(sp,rec)
            atomic_json(ROOT/'jobs'/f'infer__val__vid{vid:04d}__{method}.json',dict(job_id=f'{method}__val__vid{vid}',phase='infer_val',split='val',video_id=vid,method=method,selection_path=str(sp)))
            atomic_json(ROOT/'trees'/f'{method}__vid{vid}.json',dict(pool_positions=pos.tolist(),dense_source_indices=src[pos].tolist(),cut=cut,trajectory=trajectory))
            audits.append(dict(method=method,video_id=vid,pool_count=n,dense_count=nc,actual_k=k,uniform_k=k,
                dense_effective_fps=nc/v['duration_sec'],pool_effective_fps=n/v['duration_sec'],selection_sec=selection_sec,
                max_gap_sec=float(np.max(np.diff(ts))),pair_span_mean_sec=float(spans.mean()),pair_span_max_sec=float(spans.max()),
                first_sec=ts[0],last_sec=ts[-1],identical_to_uniform=idx==indices,overlap_uniform=len(set(idx)&set(indices)),
                unique_sorted_exact_k=True,feature_hashes={name:hashlib.sha256((fd/name).read_bytes()).hexdigest() for name in ['dino_cls.npy','dino_patch.npy']}))
            print(json.dumps(audits[-1]),flush=True)
    atomic_json(ROOT/'audit/SELECTION_AUDIT.json',audits)
    atomic_json(ROOT/'audit/UNIFORM_REUSE.json',dict(all_pass=True,rows=reuse))
    names=['METHOD_SPEC.md','select_dense.py','tree_selector.py','common.py','inference_worker.py','evaluate.py']
    atomic_json(ROOT/'events/VAL_FREEZE.json',dict(time=time.time(),self_tests=tests,new_jobs=20,reused=10,source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in names},selection_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'selections').glob('*.json')},reads_gt=False,reads_downstream=False))
    print('VAL_SELECTION_AUDIT_PASS',tests,'CPU self tests',flush=True)
if __name__=='__main__':main()
