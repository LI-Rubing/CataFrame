#!/usr/bin/env python3
import ast,csv,hashlib,json,math,pathlib,re,sys
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;REP=HERE/'reports';REP.mkdir(exist_ok=True);B=json.loads((HERE/'audit/E45_BUILD_RECORD.json').read_text());GT=json.loads((HERE/'audit/gt_target_instances.json').read_text());videos={v['video_id']:v for v in json.loads((HERE/'manifests/val10_manifest.json').read_text())['videos']}
def lf(path,const=()):
 ns={'np':np,'re':re,'json':json,'math':math};tree=ast.parse(pathlib.Path(path).read_text());nodes=[]
 for n in tree.body:
  if isinstance(n,ast.FunctionDef) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in const for t in n.targets)):nodes.append(n)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns);return ns
rwv=lf(HERE/'vendor/run_whole_video_v2.py',('PHASE_DEFINITIONS','PROMPT_VERSION'))
# Baseline exact reuse checks, once per video.
reuse=[]
for vid,v in videos.items():
 base=json.loads((HERE/f'manifests/E2__nested_uniform_0p0625fps__vid{vid}.json').read_text());pred=json.loads((HERE/f'baseline_reused/vid_{vid}/prediction.json').read_text());ia=json.loads((HERE/f'baseline_reused/vid_{vid}/interface_audit.json').read_text());prompt=rwv['build_prompt'](v['duration_sec'])
 exact=base['pool_positions']==[int(x) for x in base['pool_positions']] and base['frame_indices']==pred['sampling']['frame_indices'] and base['timestamps_sec']==pred['sampling']['frame_timestamps_sec'];prompt_ok=pred['full_prompt']==prompt and pred['prompt_version']=='whole_video_rel4_v2_20261212';model_ok=pred['model']=='@@CATAFRAME_MODEL_PATH@@' and pred['dtype']=='bfloat16' and pred['quantization'] is None;interface_ok=ia['passed'] and ia['processor_resolution']==[256,192] and ia['video_grid_thw']==[[len(base['frame_indices'])//2,12,16]]
 reuse.append({'video_id':vid,'exact_selection_timestamps':exact,'exact_prompt':prompt_ok,'model_dtype_quant':model_ok,'processor_interface':interface_ok,'reuse_approved':exact and prompt_ok and model_ok and interface_ok,'prediction':str(HERE/f'baseline_reused/vid_{vid}/prediction.json')})
# Locate expected selection docs by method/video/case tag.
e4_rows=[];e5_rows=[];errors=[]
case_tags=['case01','case02','case03','case04']
for i,r in enumerate(B['e4']):
 vid=r['video_id'];b=json.loads((HERE/f'manifests/E2__nested_uniform_0p0625fps__vid{vid}.json').read_text());base=set(b['pool_positions']);src=set(r['source_pool_positions'])
 for arm,key in [('same','same_instance'),('cross','cross_instance')]:
  method=f'e4_{key}_recovery';p=HERE/f'selections/e45__{method}__k{len(b["pool_positions"])}__vid{vid}__{case_tags[i]}.json';d=json.loads(p.read_text());pos=set(d['selected_pool_positions'])
  # Every frame outside the two target focus slots must survive; sorting may change rank pairing.
  if pos != (base-src)|set(r[f'{key}']['positions']):errors.append(f'E4 set mismatch {r["case_id"]} {key}')
  if len(d['selected_pool_positions'])!=d['k'] or len(set(d['selected_source_frame_indices']))!=d['k']:errors.append(f'E4 K {r["case_id"]} {key}')
  target=next(g for g in GT[str(vid)] if g['target_instance']==r['target_instance']);target_count=sum(target['start_sec']<=t<target['end_sec'] for t in d['timestamps_sec']);donor_count=None
  if key=='cross_instance':donor=next(g for g in GT[str(vid)] if g['target_instance']==r['cross_instance']['donor_instance']);donor_count=sum(donor['start_sec']<=t<donor['end_sec'] for t in d['timestamps_sec'])
  # Count exact preserved Qwen pairs after sorting; useful for pair-context confounding.
  bp=[b['frame_indices'][2*j:2*j+2] for j in range(len(b['frame_indices'])//2)];ap=[d['selected_source_frame_indices'][2*j:2*j+2] for j in range(d['k']//2)]
  exact_pairs=sum(a==bb for a,bb in zip(ap,bp));changed_pairs=sum(a!=bb for a,bb in zip(ap,bp))
  e4_rows.append({'case_id':r['case_id'],'video_id':vid,'target_instance':r['target_instance'],'class_id':r['class_id'],'arm':key,'q_frames':len(src),'source_timestamps_sec':r['source_times_sec'],'candidate_timestamps_sec':r[key]['times_sec'],'candidate_positions':r[key]['positions'],'candidate_similarity':r[key]['similarity'],'candidate_quality':r[key]['quality'],'candidate_motion':r[key]['motion'],'target_instance_frames_after':target_count,'donor_instance_frames_after':donor_count,'exact_preserved_pairs':exact_pairs,'changed_pair_contexts':changed_pairs,'selection_path':str(p)})
# E5 route: one same-instance pair slot per video; all non-target pair contents must remain exact.
for r in B['e5']:
 vid=r['video_id'];b=json.loads((HERE/f'manifests/E2__nested_uniform_0p0625fps__vid{vid}.json').read_text());defaults={}
 for arm in ('boundary','interior'):
  method=f'e5_{arm}_proxy';p=next((HERE/'selections').glob(f'e45__{method}__k{len(b["pool_positions"])}__vid{vid}__e5.json'));d=json.loads(p.read_text());defaults[arm]=d
  if len(set(d['selected_source_frame_indices']))!=d['k']:errors.append(f'E5 K {vid} {arm}')
  bp=[b['frame_indices'][2*j:2*j+2] for j in range(len(b['frame_indices'])//2)];ap=[d['selected_source_frame_indices'][2*j:2*j+2] for j in range(d['k']//2)]
  if sum(a!=bb for a,bb in zip(ap,bp))!=1:errors.append(f'E5 pair drift {vid} {arm}')
  inst=next(g for g in GT[str(vid)] if g['target_instance']==r['target_instance']);cnt=sum(inst['start_sec']<=t<inst['end_sec'] for t in d['timestamps_sec']);e5_rows.append({'video_id':vid,'class_id':r['class_id'],'target_instance':r['target_instance'],'pair_rank':r['pair_rank'],'arm':arm,'bounds_sec':[inst['start_sec'],inst['end_sec']],'replacement_times_sec':r[arm]['times_sec'],'mean_gt_boundary_distance_sec':r[arm]['mean_boundary_distance_sec'],'quality':r[arm]['quality'],'motion':r[arm]['motion'],'quality_residual_vs_boundary':r['quality_residual'] if arm=='interior' else 0.0,'motion_residual_vs_boundary':r['motion_residual'] if arm=='interior' else 0.0,'time_offset_residual_vs_boundary_sec':r['time_offset_residual_sec'] if arm=='interior' else 0.0,'instance_frames_after':cnt,'exact_preserved_pairs':len(bp)-1,'selection_path':str(p)})
# Serialization/leakage gate.
forbidden={'target_instance','class_id','original_phase','start_frame','end_frame','target_start_sec','target_end_sec','repeated_original_phase'}
def keys(x):
 if isinstance(x,dict):
  for k,v in x.items():yield k;yield from keys(v)
 elif isinstance(x,list):
  for v in x:yield from keys(v)
leaks=[];jobleaks=[]
for p in (HERE/'selections').glob('*.json'):
 bad=sorted(set(keys(json.loads(p.read_text())))&forbidden)
 if bad:leaks.append({'file':p.name,'keys':bad})
for p in (HERE/'jobs').glob('*.json'):
 d=json.loads(p.read_text());
 if set(d)-{'phase','job_id','video_id','method','selection_path'}:jobleaks.append({'file':p.name,'keys':sorted(d)})
for rows,name in ((e4_rows,'E4_case_audit.csv'),(e5_rows,'E5_window_audit.csv')):
 with (REP/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()})
(HERE/'audit/BASELINE_REUSE_AUDIT.json').write_text(json.dumps(reuse,indent=2)+'\n')
status={'status':'passed' if not errors and not leaks and not jobleaks and all(x['reuse_approved'] for x in reuse) else 'failed','errors':errors,'selection_label_leaks':leaks,'job_extra_keys':jobleaks,'baseline_reuse':sum(x['reuse_approved'] for x in reuse),'e4_cases':len(B['e4']),'e4_new_jobs':8,'e5_cases':len(B['e5']),'e5_new_jobs':20,'total_new_jobs':28,'selection_files':len(list((HERE/'selections').glob('*.json'))),'e4_pair_context_drift':{r['case_id']:r['changed_pair_contexts'] for r in e4_rows if r['arm']=='cross_instance'},'e5_boundary_max_mean_distance_sec':max(r['mean_gt_boundary_distance_sec'] for r in e5_rows if r['arm']=='boundary'),'e5_interior_min_mean_distance_sec':min(r['mean_gt_boundary_distance_sec'] for r in e5_rows if r['arm']=='interior'),'claim_boundary':['E4 changes true-time coverage and may shift pair grouping','E5 boundary/internal uses GT time position proxies only']}
(HERE/'audit/E45_SEQUENCE_REUSE_GATE.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status,indent=2));sys.exit(0 if status['status']=='passed' else 1)
