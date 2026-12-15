#!/usr/bin/env python3
"""Select Ours v6 from frozen DINO/BLIP caches without reading GT or scores."""
import argparse,hashlib,json,os,pathlib,sys,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,atomic_json,target_k
import numpy as np
from methods import partition_events,choose_final_frames_uniform_event_anchors
ap=argparse.ArgumentParser()
ap.add_argument('--split',choices=('val','test'),required=True)
ap.add_argument('--video-id',type=int,default=None)
ap.add_argument('--feature-root',default=os.environ.get('CATAFRAME_FEATURE_ROOT','@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache'))
args=ap.parse_args(); d,_=manifest(args.split)
videos=[v for v in d['videos'] if v.get('split',args.split)==args.split]
if args.video_id is not None: videos=[v for v in videos if int(v['video_id'])==args.video_id]
method='efs_uniform_event_anchors_guarded'; fr=pathlib.Path(args.feature_root)
for v in videos:
 vid=int(v['video_id']);t0=time.time();fd=fr/f'{args.split}_vid_{vid}'
 req=[fd/'meta.json',fd/'dino_cls.npy',fd/'dino_patch.npy',fd/'blip2_itm_phase_mean.npy',fd/'READY.json']
 miss=[str(x) for x in req if not x.exists()]
 if miss: raise RuntimeError(f'missing cached features for {vid}: {miss}')
 meta=json.loads((fd/'meta.json').read_text())
 cls=np.load(fd/'dino_cls.npy',allow_pickle=False).astype(np.float32)
 raw=np.load(fd/'dino_patch.npy',mmap_mode='r',allow_pickle=False)
 patch=np.asarray(raw,dtype=np.float32).reshape(raw.shape[0],4,4,4,4,raw.shape[-1]).mean(axis=(3,5))
 patch/=np.maximum(np.linalg.norm(patch,axis=-1,keepdims=True),1e-12)
 rel=np.load(fd/'blip2_itm_phase_mean.npy',allow_pickle=False).astype(np.float32)
 k=target_k(meta['duration_sec'])
 events,trajectory,sim=partition_events(cls,None,k=k,mode='paper',video_id=vid)
 pos,details=choose_final_frames_uniform_event_anchors(cls,patch,rel,events,k)
 orig=[int(meta['frame_indices'][i]) for i in pos]
 rec=dict(schema_version='cataframe-efs-r6',video_id=vid,split=args.split,
   method=method,k_budget=k,k=len(pos),actual_k=len(orig),candidate_count=len(cls),
   pool_positions=pos,frame_indices=orig,selected_source_frame_indices=orig,
   timestamps_sec=[float(i/meta['native_fps']) for i in orig],
   temporal_pairs=[orig[i:i+2] for i in range(0,len(orig),2)],
   selection_details=details,merge_count=len(trajectory),merge_trajectory=trajectory,
   gt_conditioned=False,oracle_diagnostic=False,
   feature_sources={'visual':'facebook/dinov2-small@ed25f3a31f01632728cabb09d1542f84ab7b0056','relevance':'BLIP2-ITM phase-mean'},
   selection_read_gt=False,downstream_scores_read=False,
   feature_hashes={'dino_cls':hashlib.sha256((fd/'dino_cls.npy').read_bytes()).hexdigest(),
     'dino_patch':hashlib.sha256((fd/'dino_patch.npy').read_bytes()).hexdigest(),
     'blip2_itm':hashlib.sha256((fd/'blip2_itm_phase_mean.npy').read_bytes()).hexdigest()},
   select_sec=time.time()-t0)
 assert len(orig)==len(set(orig))==k and orig==sorted(orig)
 # Ensure each retained frame lives in its declared Uniform bin.
 for p in details['proposals']:
  q=int(p['uniform_bucket']);base=np.asarray(sorted(set(int(round(x)) for x in np.linspace(0,len(cls)-1,k,dtype=np.float64))))
  boundaries=(base[:-1].astype(np.float64)+base[1:].astype(np.float64))/2.0
  assert int(np.searchsorted(boundaries,p['pool_position'],side='right'))==q
 sp=ROOT/'selections'/f'{method}__{args.split}__vid{vid}.json';atomic_json(sp,rec,exclusive=False)
 jp=ROOT/'jobs'/f'infer__{args.split}__{method}__vid{vid}.json'
 atomic_json(jp,dict(job_id=f'{method}__{args.split}__vid{vid}',phase=f'infer_{args.split}',
   split=args.split,video_id=vid,method=method,selection_path=str(sp)),exclusive=False)
 atomic_json(ROOT/'events'/f'V6_READY__{args.split}__vid{vid}.json',dict(
   video_id=vid,split=args.split,target_k=k,actual_k=len(orig),event_count=len(events),
   changed_bins=details['changed_bins'],uniform_overlap=details['uniform_overlap'],
   selection_sha256=hashlib.sha256(sp.read_bytes()).hexdigest(),selection_read_gt=False),exclusive=False)
 print(json.dumps(dict(video_id=vid,target_k=k,actual_k=len(orig),event_count=len(events),
   changed_bins=details['changed_bins'],uniform_overlap=details['uniform_overlap'],
   select_sec=rec['select_sec'])),flush=True)
