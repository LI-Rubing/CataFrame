#!/usr/bin/env python3
"""Build pre-registered CPU-valid E4 and E5 numerical arms."""
from __future__ import annotations
import csv,json,pathlib,random
from collections import defaultdict
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;REPO=HERE.parent;CACHE=REPO/'cataframe-prism-ours-20261213-r1';SEL=HERE/'selections';JOBS=HERE/'jobs';AUDIT=HERE/'audit';SCHEMA='cataframe-e45-r1';SEED=20261213
videos={v['video_id']:v for v in json.loads((HERE/'manifests/val10_manifest.json').read_text())['videos']};gt=json.loads((AUDIT/'gt_target_instances.json').read_text())
qrows=defaultdict(dict)
with (AUDIT/'candidate_pixel_feature_statistics.csv').open(newline='') as f:
 for r in csv.DictReader(f):qrows[int(r['video_id'])][int(r['pool_position'])]=r
def norm(x):x=np.asarray(x,dtype=float);return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def rank01(x):x=np.asarray(x,float);o=np.argsort(x,kind='mergesort');r=np.empty(len(x));r[o]=np.linspace(0,1,len(x)) if len(x)>1 else 0;return r
def sim_pair(d,c,src,dst):return .65*((d[src[0]]@d[dst[0]]+d[src[1]]@d[dst[1]])/2)+.35*((c[src[0]]@c[dst[0]]+c[src[1]]@c[dst[1]])/2)
def make_doc(vid,method,pos,indices,times,meta):
 return {'schema_version':SCHEMA,'video_id':vid,'k':len(pos),'candidate_count':len(indices),'candidate_pool':'frozen common 1-fps val10 pool','method':method,'model_input_gt':False,'gt_conditioned':False,'offline_intervention_gt_used':False,'selected_pool_positions':pos,'selected_source_frame_indices':indices,'timestamps_sec':times}
base_by_vid={};data={};base_docs={}
for vid in sorted(videos):
 b=json.loads((HERE/f'manifests/E2__nested_uniform_0p0625fps__vid{vid}.json').read_text());meta=json.loads((CACHE/f'pool_meta/vid_{vid}/meta.json').read_text());ts=np.asarray(meta['frame_timestamps_sec']);d=norm(np.load(CACHE/f'feature_cache/vid_{vid}/dinov2.npy'));c=norm(np.load(CACHE/f'feature_cache/vid_{vid}/clip_l14_336.npy'));n=len(ts)
 sharp=np.asarray([float(qrows[vid][i]['sharpness'] or 0) for i in range(n)]);glare=np.asarray([float(qrows[vid][i]['glare_fraction'] or 0) for i in range(n)]);qual=rank01(sharp)-rank01(glare);motion=rank01(np.asarray([float(qrows[vid][i]['dino_adjacent_cosine_distance'] or 0) for i in range(n)]))
 basepos=[int(x) for x in b['pool_positions']];baseidx=[int(x) for x in b['frame_indices']];bts=[float(x) for x in b['timestamps_sec']]
 base_docs[vid]=make_doc(vid,'e2_uniform_0p0625fps',basepos,baseidx,bts,meta);data[vid]={'base':basepos,'idx':baseidx,'ts':bts,'meta':meta,'times':ts,'dino':d,'clip':c,'qual':qual,'motion':motion,'n':n};base_by_vid[vid]=b
# E4 explicit true recurrence cases.
e4_records=[];e4_docs={}
for vid,inst in [(810,3),(856,3),(856,4),(921,3)]:
 d=data[vid];base=set(d['base']);target=next(g for g in gt[str(vid)] if g['target_instance']==inst);focus_ranks=[i for i,p in enumerate(d['base']) if target['start_sec']<=d['ts'][i]<target['end_sec']]
 pair_candidates=[]
 for a_i,i in enumerate(focus_ranks):
  for j in focus_ranks[a_i+1:]:
   if i%2==0 and j==i+1:pair_candidates.append((i,j))
 chosen_ranks=pair_candidates[0] if pair_candidates else focus_ranks[:2]
 if len(chosen_ranks)!=2:raise RuntimeError((vid,inst,chosen_ranks))
 src=tuple(d['base'][r] for r in chosen_ranks)
 def candidates_for(g):
  pp=[i for i in range(d['n']) if g['start_sec']<=d['times'][i]<g['end_sec'] and i not in base]
  return pp
 same_pool=candidates_for(target)
 same_options=[]
 for ai,a in enumerate(same_pool):
  for b in same_pool[ai+1:]:same_options.append({'positions':[a,b],'times_sec':[float(d['times'][a]),float(d['times'][b])],'similarity':float(sim_pair(d['dino'],d['clip'],src,(a,b))),'quality':float((d['qual'][a]+d['qual'][b])/2),'motion':float((d['motion'][a]+d['motion'][b])/2)})
 same=max(same_options,key=lambda x:(x['similarity'],-abs(x['quality'])))
 cross_options=[]
 for donor in [g for g in gt[str(vid)] if g['original_phase']==target['original_phase'] and g['target_instance']!=inst]:
  pp=candidates_for(donor)
  for ai,a in enumerate(pp):
   for b in pp[ai+1:]:
    o={'positions':[a,b],'times_sec':[float(d['times'][a]),float(d['times'][b])],'similarity':float(sim_pair(d['dino'],d['clip'],src,(a,b))),'quality':float((d['qual'][a]+d['qual'][b])/2),'motion':float((d['motion'][a]+d['motion'][b])/2),'donor_instance':donor['target_instance']};cross_options.append(o)
 cross_pool=[x for x in cross_options if x['similarity']>=same['similarity']-0.05]
 if not cross_pool:cross_pool=cross_options
 cross=min(cross_pool,key=lambda x:(abs(x['quality']-same['quality'])+abs(x['motion']-same['motion']),-x['similarity']))
 for arm,cand,key in (('same_instance',same,'e4_same_instance_recovery'),('cross_instance',cross,'e4_cross_instance_recovery')):
  pos=d['base'].copy()
  for slot,p in zip(chosen_ranks,cand['positions']):pos[slot]=p
  pos=sorted(pos);assert len(pos)==len(set(pos))==len(d['base'])
  idx=[int(d['meta']['frame_indices'][i]) for i in pos];times=[float(d['times'][i]) for i in pos]
  doc=make_doc(vid,key,pos,idx,times,d['meta']);doc.update({'gt_conditioned':True,'offline_intervention_gt_used':True});e4_docs[(vid,inst,arm)]=doc
 e4_records.append({'case_id':f'vid{vid}_inst{inst}','video_id':vid,'target_instance':inst,'class_id':target['class_id'],'original_phase':target['original_phase'],'source_ranks':list(chosen_ranks),'source_pool_positions':list(src),'source_times_sec':[float(d['times'][p]) for p in src],'same_instance':same,'cross_instance':cross,'same_quality_residual':abs(same['quality']-cross['quality']),'same_motion_residual':abs(same['motion']-cross['motion']),'time_coverage_note':'cross-instance timestamps are real donor-instance times and therefore change chronological coverage'})
# E5 one boundary-proxy and one interior-proxy arm per video.
e5_records=[];e5_docs={}
for vid in sorted(videos):
 d=data[vid];base=set(d['base']);k=len(d['base']);best_any=None
 for pr in range(k//2):
  src=(d['base'][2*pr],d['base'][2*pr+1]);hits=[g for g in gt[str(vid)] if all(g['start_sec']<=d['times'][p]<g['end_sec'] for p in src)]
  if len(hits)!=1:continue
  g=hits[0];lo=d['base'][2*pr-1]+1 if pr>0 else 0;hi=d['base'][2*pr+2]-1 if pr+2<k else d['n']-1;pp=[i for i in range(lo,hi+1) if i not in base and g['start_sec']<=d['times'][i]<g['end_sec']]
  opts=[]
  for ai,a in enumerate(pp):
   for b in pp[ai+1:]:
    dists=[min(abs(float(d['times'][a])-g['start_sec']),abs(float(d['times'][a])-g['end_sec'])),min(abs(float(d['times'][b])-g['start_sec']),abs(float(d['times'][b])-g['end_sec']))]
    opts.append({'positions':[a,b],'times_sec':[float(d['times'][a]),float(d['times'][b])],'mean_boundary_distance_sec':float(np.mean(dists)),'quality':float((d['qual'][a]+d['qual'][b])/2),'motion':float((d['motion'][a]+d['motion'][b])/2)})
  if len(opts)<2:continue
  boundary=min(opts,key=lambda x:(x['mean_boundary_distance_sec'],x['quality']))
  if boundary['mean_boundary_distance_sec']>16.0:continue
  maxd=max(o['mean_boundary_distance_sec'] for o in opts);inner=[o for o in opts if o['mean_boundary_distance_sec']>=maxd-3]
  interior=min(inner,key=lambda o:(abs(o['quality']-boundary['quality']),abs(o['motion']-boundary['motion']), -o['mean_boundary_distance_sec']))
  sep=interior['mean_boundary_distance_sec']-boundary['mean_boundary_distance_sec']
  if best_any is None or sep>best_any['separation_sec']:
   best_any={'pair_rank':pr,'target_instance':g['target_instance'],'class_id':g['class_id'],'legal_interval':[lo,hi],'source_pool_positions':list(src),'source_times_sec':[float(d['times'][p]) for p in src],'boundary':boundary,'interior':interior,'separation_sec':sep}
 if best_any is None:raise RuntimeError(f'no E5 case vid={vid}')
 for arm,cand,method in (('boundary',best_any['boundary'],'e5_boundary_proxy'),('interior',best_any['interior'],'e5_interior_proxy')):
  pos=d['base'].copy();pr=best_any['pair_rank'];pos[2*pr:2*pr+2]=cand['positions'];pos=sorted(pos);idx=[int(d['meta']['frame_indices'][i]) for i in pos];times=[float(d['times'][i]) for i in pos];doc=make_doc(vid,method,pos,idx,times,d['meta']);doc.update({'gt_conditioned':True,'offline_intervention_gt_used':True,'case_id':f'vid{vid}_e5','replacement_pair_rank':pr,'source_pool_positions':best_any['source_pool_positions']});e5_docs[(vid,arm)]=doc
 e5_records.append({'case_id':f'vid{vid}_e5','video_id':vid,**best_any,'quality_residual':abs(best_any['boundary']['quality']-best_any['interior']['quality']),'motion_residual':abs(best_any['boundary']['motion']-best_any['interior']['motion']),'time_offset_residual_sec':abs(np.mean(best_any['boundary']['times_sec'])-np.mean(best_any['interior']['times_sec'])),'semantic_role':'GT_time_position_proxy_only'})
# Serialize selections and intervention jobs; baseline files are retained for exact reuse.
all_docs={}
for vid,doc in base_docs.items():all_docs[(vid,'e2_uniform_0p0625fps','base')]=doc
e4_tags={'vid810_inst3':'case01','vid856_inst3':'case02','vid856_inst4':'case03','vid921_inst3':'case04'}
for (vid,inst,arm),doc in e4_docs.items():all_docs[(vid,doc['method'],e4_tags[f'vid{vid}_inst{inst}'])]=doc
for (vid,arm),doc in e5_docs.items():all_docs[(vid,doc['method'],'e5')]=doc
for (vid,method,tag),doc in sorted(all_docs.items()):
 p=SEL/f'e45__{method}__k{doc["k"]}__vid{vid}__{tag}.json';p.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+'\n')
 if method!='e2_uniform_0p0625fps':
  jid=f'E45__{method}__k{doc["k"]}__vid{vid}__{tag}';j={'phase':'E4_E5','job_id':jid,'video_id':vid,'method':method,'selection_path':str(p.relative_to(HERE))}
  (JOBS/f'{jid}.json').write_text(json.dumps(j,indent=2)+'\n')
(AUDIT/'E45_BUILD_RECORD.json').write_text(json.dumps({'status':'built','schema':SCHEMA,'e4':e4_records,'e5':e5_records,'selection_files':len(all_docs),'jobs':len(list(JOBS.glob('*.json'))),'baseline_reuse':10,'claim_boundaries':['E4 time coverage changes with donor origin; not pure visual causality','E5 boundary/internal is a GT-time-position proxy, not verified operation change']},indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'selection_files':len(all_docs),'jobs':len(list(JOBS.glob('*.json'))),'e4':e4_records,'e5':e5_records},indent=2))
