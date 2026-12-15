#!/usr/bin/env python3
"""Build one-shot sparse E3 feasibility protocol from E2 0.0625-fps skeleton."""
from __future__ import annotations
import csv,hashlib,json,pathlib,random
from collections import defaultdict
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
REPO=HERE.parent
CACHE=REPO/'cataframe-prism-ours-20261213-r1'
SEL=HERE/'selections';JOBS=HERE/'jobs';AUDIT=HERE/'audit';REP=HERE/'reports'
SCHEMA='cataframe-e3-sparse-00625-r1';SEED=20261213;METHODS=('e2_uniform_0p0625fps','sparse_same_stage_visual','sparse_same_stage_control')
videos={v['video_id']:v for v in json.loads((HERE/'manifests/val10_manifest.json').read_text())['videos']}
gt=json.loads((AUDIT/'gt_target_instances.json').read_text())
quality_rows=defaultdict(dict)
with (AUDIT/'candidate_pixel_feature_statistics.csv').open(newline='') as f:
 for row in csv.DictReader(f):quality_rows[int(row['video_id'])][int(row['pool_position'])]=row

def norm(x):
 x=np.asarray(x,dtype=np.float64);return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def rank01(x):
 x=np.asarray(x,dtype=np.float64);o=np.argsort(x,kind='mergesort');r=np.empty(len(x));r[o]=np.linspace(0,1,len(x)) if len(x)>1 else 0;return r
def sim_pair(d,c,src,dst):return .65*((d[src[0]]@d[dst[0]]+d[src[1]]@d[dst[1]])/2)+.35*((c[src[0]]@c[dst[0]]+c[src[1]]@c[dst[1]])/2)
def inside(i,t):return t['start_sec']<=float(times_cache[i])<t['end_sec']
records=[];docs={}
for vid in sorted(videos):
 mp=HERE/f'manifests/E2__nested_uniform_0p0625fps__vid{vid}.json';base=json.loads(mp.read_text())
 meta=json.loads((CACHE/f'pool_meta/vid_{vid}/meta.json').read_text());n=len(meta['frame_indices']);k=len(base['pool_positions'])
 times_cache=np.asarray(meta['frame_timestamps_sec'],dtype=float)
 dino=norm(np.load(CACHE/f'feature_cache/vid_{vid}/dinov2.npy'));clip=norm(np.load(CACHE/f'feature_cache/vid_{vid}/clip_l14_336.npy'))
 sharp=np.asarray([float(quality_rows[vid][i]['sharpness'] or 0) for i in range(n)]);glare=np.asarray([float(quality_rows[vid][i]['glare_fraction'] or 0) for i in range(n)]);quality=rank01(sharp)-rank01(glare)
 basepos=[int(x) for x in base['pool_positions']];baseindices=[int(x) for x in base['frame_indices']];baseset=set(basepos)
 assert len(basepos)==len(baseindices)==k and len(set(basepos))==k and basepos==sorted(basepos) and k%2==0
 # Enumerate every replaceable pair. This uses GT only on the control side.
 eligible=[]
 for pr in range(k//2):
  src=(basepos[2*pr],basepos[2*pr+1]);hits=[g for g in gt[str(vid)] if inside(src[0],g) and inside(src[1],g)]
  if len(hits)!=1:continue
  target=hits[0]
  lower=basepos[2*pr-1]+1 if pr>0 else 0
  upper=basepos[2*pr+2]-1 if pr+2<k else n-1
  cands=[i for i in range(lower,upper+1) if i not in baseset and inside(i,target)]
  opts=[]
  for ai,a in enumerate(cands):
   for b in cands[ai+1:]:
    opts.append({'positions':(a,b),'times_sec':(float(times_cache[a]),float(times_cache[b])),'visual_similarity':float(sim_pair(dino,clip,src,(a,b))),'quality':float((quality[a]+quality[b])/2),'mean_abs_time_offset_sec':float((abs(times_cache[a]-times_cache[src[0]])+abs(times_cache[b]-times_cache[src[1]]))/2),'pair_span_error_sec':abs(float(times_cache[b]-times_cache[a])-(times_cache[src[1]]-times_cache[src[0]]))})
  if len(opts)>=2:
   eligible.append({'pair_rank':pr,'source_pair':src,'source_times_sec':[float(times_cache[src[0]]),float(times_cache[src[1]])],'target_instance':int(target['target_instance']),'class_id':int(target['class_id']),'legal_pool_interval':[lower,upper],'legal_window_sec':float(times_cache[upper]-times_cache[lower]),'candidate_pairs':len(opts),'options':opts})
 # Balance target GT classes by a predeclared video-id rotation; within chosen class,
 # use the pair with the most legal candidates, never the visual contrast.
 desired=(vid//100)%4+1
 pool=[x for x in eligible if x['class_id']==desired] or list(eligible)
 if not pool: raise RuntimeError(f'no eligible pair vid={vid}')
 pool.sort(key=lambda x:(-x['candidate_pairs'],x['pair_rank']))
 selected=None
 for t in pool:
  sims=np.asarray([o['visual_similarity'] for o in t['options']]);median=float(np.median(sims))
  for lo_t,lo_q,band in ((4.0,.25,'predeclared'),(8.0,.40,'relaxed_reported')):
   for a in sorted(t['options'],key=lambda o:-o['visual_similarity']):
    bp=[b for b in t['options'] if b['positions']!=a['positions'] and b['visual_similarity']<=median and abs(b['mean_abs_time_offset_sec']-a['mean_abs_time_offset_sec'])<=lo_t and abs(b['pair_span_error_sec']-a['pair_span_error_sec'])<=lo_t and abs(b['quality']-a['quality'])<=lo_q]
    if bp:
     rng=random.Random(SEED+vid*1009+t['pair_rank']);b=rng.choice(sorted(bp,key=lambda x:x['positions']))
     selected={**t,'visual':a,'control':b,'similarity_median':median,'control_band':band,'time_match_abs_sec':abs(a['mean_abs_time_offset_sec']-b['mean_abs_time_offset_sec']),'span_match_abs_sec':abs(a['pair_span_error_sec']-b['pair_span_error_sec']),'quality_match_abs':abs(a['quality']-b['quality'])}
     break
   if selected:break
  if selected:break
 if selected is None: raise RuntimeError(f'no matched control vid={vid}')
 vis=basepos.copy();con=basepos.copy();pr=selected['pair_rank'];vis[2*pr:2*pr+2]=list(selected['visual']['positions']);con[2*pr:2*pr+2]=list(selected['control']['positions']);vis=sorted(vis);con=sorted(con)
 for arm,pos,key in ((METHODS[1],vis,'visual'),(METHODS[2],con,'control')):
  assert len(pos)==len(set(pos))==k
  assert set(pos)-baseset==set(selected[key]['positions'])
 common={'schema_version':SCHEMA,'video_id':vid,'k':k,'candidate_count':n,'candidate_pool':'frozen common 1-fps val10 pool','model_input_gt':False}
 docs[(vid,METHODS[0])]={**common,'method':METHODS[0],'method_display_name':'E2 nested uniform 0.0625fps sparse skeleton','gt_conditioned':False,'offline_intervention_gt_used':False,'selected_pool_positions':basepos,'selected_source_frame_indices':baseindices,'timestamps_sec':[float(x) for x in base['timestamps_sec']]}
 for m,pos,key in ((METHODS[1],vis,'visual'),(METHODS[2],con,'control')):
  docs[(vid,m)]={**common,'method':m,'method_display_name':'same-GT-stage visual-neighbor pair (semantic validity unverified)' if key=='visual' else 'same-GT-stage random control matched on time, span and quality (semantic validity unverified)','gt_conditioned':True,'offline_intervention_gt_used':True,'selected_pool_positions':pos,'selected_source_frame_indices':[int(meta['frame_indices'][i]) for i in pos],'timestamps_sec':[float(times_cache[i]) for i in pos],'replacement_pair_rank':pr}
 records.append({'video_id':vid,'k':k,'base_pool_positions':basepos,'base_source_indices':baseindices,'base_timestamps_sec':base['timestamps_sec'],'visual_pool_positions':vis,'visual_source_indices':[int(meta['frame_indices'][i]) for i in vis],'visual_timestamps_sec':[float(times_cache[i]) for i in vis],'control_pool_positions':con,'control_source_indices':[int(meta['frame_indices'][i]) for i in con],'control_timestamps_sec':[float(times_cache[i]) for i in con],'target_pair_rank':pr,'target_instance':selected['target_instance'],'class_id':selected['class_id'],'legal_pool_interval':selected['legal_pool_interval'],'legal_window_sec':selected['legal_window_sec'],'candidate_pairs':selected['candidate_pairs'],'similarity_median':selected['similarity_median'],'control_band':selected['control_band'],'source_pair':selected['source_pair'],'source_times_sec':selected['source_times_sec'],'visual_pair':selected['visual'],'control_pair':selected['control'],'time_match_abs_sec':selected['time_match_abs_sec'],'span_match_abs_sec':selected['span_match_abs_sec'],'quality_match_abs':selected['quality_match_abs'],'replacement_ratio':2/k,'semantic_validity':'unverified'})
for (vid,m),d in sorted(docs.items()):
 path=SEL/f'e3s__{m}__k{d["k"]}__vid{vid}.json'
 if path.exists():raise RuntimeError(path)
 path.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
 if m!=METHODS[0]:
  jid=f'E3S__{m}__k{d["k"]}__vid{vid}'
  (JOBS/f'{jid}.json').write_text(json.dumps({'phase':'E3_SPARSE','job_id':jid,'video_id':vid,'method':m,'selection_path':str(path.relative_to(HERE))},indent=2)+'\n')
(AUDIT/'SPARSE_BUILD_RECORD.json').write_text(json.dumps({'status':'built','schema':SCHEMA,'records':records,'selection_files':len(docs),'model_jobs':len(list(JOBS.glob('*.json'))),'reused_baseline_jobs':len(records),'target_rule':'predeclared video-id class rotation; within class choose pair with most legal candidates, never choose by visual contrast','control_rule':'for the same target pair, deterministic-random sample below candidate-pair median visual similarity under time/span/quality matching; relaxation recorded per video','gt_boundary':'GT-only locate candidate stage/pair in this audit; omitted from model-facing selection and job files','claim_boundary':'feature similarity is a manipulation check, not operation semantics'},indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'videos':len(records),'jobs':len(list(JOBS.glob('*.json'))),'baseline_reused':len(records),'targets':[{'video':r['video_id'],'k':r['k'],'class':r['class_id'],'window_sec':r['legal_window_sec'],'candidate_pairs':r['candidate_pairs'],'ratio':r['replacement_ratio'],'band':r['control_band']} for r in records]},indent=2))
