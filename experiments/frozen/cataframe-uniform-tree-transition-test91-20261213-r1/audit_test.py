"""Offline-only GT audit. Never imported by selector or inference."""
import sys,json,csv,pathlib,collections
import numpy as np
from scipy.optimize import linear_sum_assignment
R=pathlib.Path(__file__).resolve().parent;O=R;OLD=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-uniform-tree-boundary-20261213-r1')
sys.path.insert(0,str(R));from common import atomic_json,MAP,manifest
G=collections.defaultdict(list)
for a in csv.DictReader(open('@@CATAFRAME_ANNOTATIONS@@')):
 G[int(a['video_id'])].append(dict(s=int(a['start_frame'])/25,e=(int(a['end_frame'])+1)/25,orig=int(a['phase_id']),c=MAP.get(int(a['phase_id']),0)))
e=sorted((O/'evaluations').glob('test_*/instances.json'))[-1];inst=json.loads(e.read_text());_,vm=manifest('test');vm={k:v for k,v in vm.items() if v.get('split')=='test'};rows=[];edges=[];merges=[];diagn=[]
for method in ['uniform_common1fps','coverage_tree','boundary_tree','transition_penalty','transition_retain','transition_both']:
 for vid,v in vm.items():
  p=json.loads(next((O/'results').glob(f'{method}__test__vid{vid}/attempt_*/prediction.json')).read_text());t=np.asarray(p['sampling']['frame_timestamps_sec']);anns=sorted(G[vid],key=lambda x:x['s'])
  # Only contiguous annotation boundaries: mapped transitions and original transitions both reported.
  gb=[dict(time=b['s'],left=a['c'],right=b['c'],original_left=a['orig'],original_right=b['orig']) for a,b in zip(anns,anns[1:]) if abs(a['e']-b['s'])<.081 and a['orig']!=b['orig']]
  pb=[dict(time=b['start_sec'],left=int(a['phase_id']),right=int(b['phase_id'])) for a,b in zip(p['segments'],p['segments'][1:]) if int(a['phase_id'])!=int(b['phase_id'])]
  for b in gb:
   z=t[t<b['time']];w=t[t>=b['time']];same=[x for x in pb if (x['left'],x['right'])==(b['left'],b['right'])]
   edges.append(dict(method=method,video_id=vid,**b,before_sec=float(b['time']-z[-1]) if len(z) else None,after_sec=float(w[0]-b['time']) if len(w) else None,nearest_predicted_same_transition_error_sec=min([abs(x['time']-b['time']) for x in same],default=None),mapped_transition=b['left']!=b['right']))
  matched=[]
  # One-to-one boundary matching within directed class transition. Unmatched reported, not silently dropped.
  for key in set((b['left'],b['right']) for b in gb if b['left']!=b['right']):
   aa=[b['time'] for b in gb if (b['left'],b['right'])==key];bb=[b['time'] for b in pb if (b['left'],b['right'])==key]
   if aa and bb:
    cost=abs(np.asarray(aa)[:,None]-np.asarray(bb)[None,:]);ii,jj=linear_sum_assignment(cost);matched.extend(cost[ii,jj].tolist())
  own=[i for i in inst if i['method']==method and i['video_id']==vid]
  for i in own:
   overlap=[q for q in p['segments'] if int(q['phase_id'])==i['class_id'] and min(q['end_sec'],i['end_sec'])>max(q['start_sec'],i['start_sec'])]
   item=dict(method=method,video_id=vid,gt_instance=i['gt_instance'],class_id=i['class_id'],evidence=i['selected_unique_frames'],missed_iou25=not i['match_iou25'],same_class_overlapping_fragments=len(overlap),**{k:i[k] for k in ['start_sec','end_sec','iou']});diagn.append(item)
  cross=[];finalcross=[]
  if method!='uniform_common1fps':
   tr=json.loads(((OLD if method in ['coverage_tree','boundary_tree'] else O)/'trees'/f'{method}__test__vid{vid}.json').read_text());pairs=np.asarray(tr['dense_source_pairs'])/v['fps'];bt=np.asarray([b['time'] for b in gb if b['left']!=b['right']]);origbt=np.asarray([b['time'] for b in gb])
   for typ,ns in [('merge',tr['trajectory']),('cut',tr['cut'])]:
    for node in ns:
     a=float(pairs[node['start'],0]);b=float(pairs[node['end']-1,1]);x=int(((bt>a)&(bt<=b)).sum());ox=int(((origbt>a)&(origbt<=b)).sum());merges.append(dict(method=method,video_id=vid,kind=typ,node=node['id'],start_sec=a,end_sec=b,mapped_crossings=x,original_crossings=ox,rep=node['rep']));(cross if typ=='merge' else finalcross).append(x>0)
  rows.append(dict(method=method,video_id=vid,merge_cross_frequency=float(np.mean(cross)) if cross else None,cut_cross_frequency=float(np.mean(finalcross)) if finalcross else None,boundary_matched=len(matched),boundary_gt=sum(b['left']!=b['right'] for b in gb),boundary_mae_sec=float(np.mean(matched)) if matched else None,missed_instances=sum(not i['match_iou25'] for i in own),instances=len(own),fragmented_instances=sum(x['same_class_overlapping_fragments']>1 for x in diagn if x['method']==method and x['video_id']==vid)))
for name,data in [('new_per_video',rows),('new_boundary_sides',edges),('new_merge_crossings',merges),('new_instance_diagnostics',diagn)]:atomic_json(R/'audit'/f'{name}.json',data,exclusive=False)
summary=[]
for m in ['uniform_common1fps','coverage_tree','boundary_tree','transition_penalty','transition_retain','transition_both']:
 rr=[r for r in rows if r['method']==m];ee=[e for e in edges if e['method']==m and e['mapped_transition']];mm=[x for x in merges if x['method']==m and x['kind']=='merge'];cc=[x for x in merges if x['method']==m and x['kind']=='cut']
 summary.append(dict(method=m,merge_crossings=sum(x['mapped_crossings']>0 for x in mm),merges=len(mm),cut_crossings=sum(x['mapped_crossings']>0 for x in cc),cuts=len(cc),mean_before_sec=float(np.mean([x['before_sec'] for x in ee if x['before_sec'] is not None])),mean_after_sec=float(np.mean([x['after_sec'] for x in ee if x['after_sec'] is not None])),matched_boundaries=sum(r['boundary_matched'] for r in rr),gt_boundaries=sum(r['boundary_gt'] for r in rr),boundary_mae_sec=float(np.average([r['boundary_mae_sec'] for r in rr if r['boundary_mae_sec'] is not None],weights=[r['boundary_matched'] for r in rr if r['boundary_mae_sec'] is not None])),missed_instances=sum(r['missed_instances'] for r in rr),fragmented_instances=sum(r['fragmented_instances'] for r in rr)))
atomic_json(R/'audit/NEW_SUMMARY.json',summary,exclusive=False);print(json.dumps(summary,indent=2))
