#!/usr/bin/env python3
"""CPU-only selection audit. Reads selections/caches; never GT or predictions."""
import argparse,hashlib,json,pathlib,sys
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,target_k,atomic_json
ap=argparse.ArgumentParser();ap.add_argument('--split',choices=('val','test'),required=True);args=ap.parse_args()
d,_=manifest(args.split);videos=[v for v in d['videos'] if v.get('split',args.split)==args.split];method='efs_uniform_event_anchors_guarded';rows=[]
for v in videos:
 vid=int(v['video_id']);sp=ROOT/'selections'/f'{method}__{args.split}__vid{vid}.json';r=json.loads(sp.read_text())
 fd=ROOT.parent/'cataframe-efs-20261213-r1/feature_cache'/f'{args.split}_vid_{vid}'
 # Feature root may be outside a sibling checkout in other deployments.
 if not fd.exists(): fd=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')/f'{args.split}_vid_{vid}'
 meta=json.loads((fd/'meta.json').read_text());n=len(meta['frame_indices']);k=target_k(meta['duration_sec'])
 pos=[int(x) for x in r['pool_positions']];orig=[int(x) for x in r['frame_indices']]
 expected=sorted(set(int(round(x)) for x in np.linspace(0,n-1,num=k,dtype=np.float64)))
 bins=[]
 boundaries=(np.asarray(expected[:-1],dtype=np.float64)+np.asarray(expected[1:],dtype=np.float64))/2.0
 for p in pos:bins.append(min(k-1,int(np.searchsorted(boundaries,p,side='right'))))
 changed=[]
 for q,u in enumerate(expected):
  p=pos[q]
  if p!=u: changed.append(dict(bucket=q,uniform_pool_position=u,selected_pool_position=p,
      uniform_source_frame_index=int(meta['frame_indices'][u]),selected_source_frame_index=int(meta['frame_indices'][p])))
 checks={
  'target_k_exact':r['k_budget']==k and r['actual_k']==k,
  'actual_k_unique':len(pos)==len(set(pos))==len(orig)==len(set(orig))==k,
  'one_per_uniform_bin':len(set(bins))==k and bins==list(range(k)),
  'source_timestamps_recomputed':orig==[int(meta['frame_indices'][i]) for i in pos],
  'true_timestamps_sorted':r['timestamps_sec']==[float(i/meta['native_fps']) for i in orig] and orig==sorted(orig),
  'changed_bins_within_cap':len(changed)==r['selection_details']['changed_bins']<=10,
  'uniform_anchor_in_own_bin':all(int(np.searchsorted(boundaries,int(u),side='right'))==q for q,u in enumerate(expected)),
  'selection_reads_gt_false':r.get('selection_read_gt') is False,
  'downstream_scores_unread_false':r.get('downstream_scores_read') is False,
  'event_count_10':r['selection_details']['event_count']==10,
 }
 row=dict(video_id=vid,target_k=k,actual_k=len(pos),candidate_count=n,uniform_overlap=k-len(changed),changed_bins=len(changed),changed=changed,checks=checks,pass_=all(checks.values()),selection_sha256=hashlib.sha256(sp.read_bytes()).hexdigest(),selection_path=str(sp))
 rows.append(row)
obj=dict(split=args.split,method=method,videos=len(rows),all_pass=all(r['pass_'] for r in rows),rows=rows,gt_read=False,downstream_scores_read=False)
out=ROOT/'events'/f'{args.split.upper()}_V6_SELECTION_AUDIT.json';atomic_json(out,obj,exclusive=False)
print(json.dumps({'split':args.split,'videos':len(rows),'all_pass':obj['all_pass'],'changed_bins':{r['video_id']:r['changed_bins'] for r in rows},'output':str(out)}))
raise SystemExit(0 if obj['all_pass'] else 1)
