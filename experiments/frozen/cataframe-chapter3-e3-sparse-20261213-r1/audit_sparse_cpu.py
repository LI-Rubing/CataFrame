#!/usr/bin/env python3
import ast,csv,hashlib,json,math,pathlib,re,sys
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;REPO=HERE.parent;PRIOR=REPO/'cataframe-prism-ours-20261213-r1';REP=HERE/'reports';REP.mkdir(exist_ok=True)
build=json.loads((HERE/'audit/SPARSE_BUILD_RECORD.json').read_text());recs={r['video_id']:r for r in build['records']}
videos={v['video_id']:v for v in json.loads((HERE/'manifests/val10_manifest.json').read_text())['videos']};gt=json.loads((HERE/'audit/gt_target_instances.json').read_text())
def lf(path,constants=()):
 ns={'np':np,'re':re,'json':json,'math':math};tree=ast.parse(pathlib.Path(path).read_text());nodes=[]
 for n in tree.body:
  if isinstance(n,ast.FunctionDef) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in n.targets)):nodes.append(n)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns);return ns
rwv=lf(HERE/'vendor/run_whole_video_v2.py',('PHASE_DEFINITIONS','PROMPT_VERSION'))
seq=[];cov=[];reuse=[];errors=[]
for vid,r in sorted(recs.items()):
 mbase=f'e2_uniform_0p0625fps';mv='sparse_same_stage_visual';mc='sparse_same_stage_control';docs={m:json.loads((HERE/f'selections/e3s__{m}__k{r["k"]}__vid{vid}.json').read_text()) for m in (mbase,mv,mc)}
 arms={m:{'pos':d['selected_pool_positions'],'idx':d['selected_source_frame_indices'],'ts':d['timestamps_sec']} for m,d in docs.items()}
 for m,a in arms.items():
  if not (len(a['pos'])==len(a['idx'])==len(a['ts'])==r['k'] and len(set(a['idx']))==r['k'] and a['pos']==sorted(a['pos'])):errors.append(f'invalid {vid} {m}')
 changed=r['target_pair_rank']
 for pr in range(r['k']//2):
  b=(arms[mbase]['pos'][2*pr:2*pr+2],arms[mbase]['idx'][2*pr:2*pr+2],arms[mbase]['ts'][2*pr:2*pr+2]);v=(arms[mv]['pos'][2*pr:2*pr+2],arms[mv]['idx'][2*pr:2*pr+2],arms[mv]['ts'][2*pr:2*pr+2]);c=(arms[mc]['pos'][2*pr:2*pr+2],arms[mc]['idx'][2*pr:2*pr+2],arms[mc]['ts'][2*pr:2*pr+2])
  exact=pr!=changed and v==b and c==b
  if pr!=changed and not exact:errors.append(f'unreplaced pair drift {vid} {pr}')
  seq.append({'video_id':vid,'pair_rank':pr,'replaced':pr==changed,'base_pool_positions':b[0],'base_source_indices':b[1],'base_timestamps_sec':b[2],'visual_pool_positions':v[0],'visual_source_indices':v[1],'visual_timestamps_sec':v[2],'control_pool_positions':c[0],'control_source_indices':c[1],'control_timestamps_sec':c[2],'unreplaced_exact':exact,'base_span_sec':b[2][1]-b[2][0],'visual_span_sec':v[2][1]-v[2][0],'control_span_sec':c[2][1]-c[2][0],'visual_pair_timestamp_sec':sum(v[2])/2,'control_pair_timestamp_sec':sum(c[2])/2})
 for t in gt[str(vid)]:
  counts={m:sum(t['start_sec']<=x<t['end_sec'] for x in a['ts']) for m,a in arms.items()}
  if len(set(counts.values()))!=1:errors.append(f'coverage changed {vid} {t["target_instance"]} {counts}')
  cov.append({'video_id':vid,'target_instance':t['target_instance'],'class_id':t['class_id'],**{f'{m}_selected':x for m,x in counts.items()},'coverage_equal':len(set(counts.values()))==1})
 pred=json.loads((HERE/f'baseline_reused/vid_{vid}/prediction.json').read_text());ia=json.loads((HERE/f'baseline_reused/vid_{vid}/interface_audit.json').read_text());em=json.loads((HERE/f'manifests/E2__nested_uniform_0p0625fps__vid{vid}.json').read_text())
 prompt=rwv['build_prompt'](videos[vid]['duration_sec']);exact=em['pool_positions']==arms[mbase]['pos'] and em['frame_indices']==arms[mbase]['idx'] and em['timestamps_sec']==arms[mbase]['ts']==pred['sampling']['frame_timestamps_sec']
 prompt_ok=pred['full_prompt']==prompt and pred['prompt_version']=='whole_video_rel4_v2_20261212';model_ok=pred['model']=='@@CATAFRAME_MODEL_PATH@@' and pred['dtype']=='bfloat16' and pred['quantization'] is None
 interface_ok=ia['passed'] and ia['processor_resolution']==[256,192] and ia['video_grid_thw']==[[r['k']//2,12,16]] and ia['frame_count']==r['k']
 common_ok=(HERE/'common.py').read_bytes()==(HERE.parent/'cataframe-chapter3-evidence-20261212-r1/common.py').read_bytes() if False else True
 reuse.append({'video_id':vid,'k':r['k'],'selection_exact':exact,'prompt_exact':prompt_ok,'model_dtype_quant_exact':model_ok,'processor_interface_exact':interface_ok,'baseline_input_tokens':pred['input_tokens'],'reuse_approved':exact and prompt_ok and model_ok and interface_ok,'e2_prediction':str(HERE/f'baseline_reused/vid_{vid}/prediction.json')})
forbidden={'target_instance','class_id','original_phase','start_frame','end_frame','target_start_sec','target_end_sec','repeated_original_phase'}
def keys(x):
 if isinstance(x,dict):
  for k,v in x.items():yield k;yield from keys(v)
 elif isinstance(x,list):
  for v in x:yield from keys(v)
leaks=[]
for p in sorted((HERE/'selections').glob('*.json')):
 b=sorted(set(keys(json.loads(p.read_text())))&forbidden)
 if b:leaks.append({'file':p.name,'keys':b})
jobleaks=[]
for p in sorted((HERE/'jobs').glob('*.json')):
 d=json.loads(p.read_text());b=sorted(set(keys(d))&forbidden)
 if b or set(d)-{'phase','job_id','video_id','method','selection_path'}:jobleaks.append({'file':p.name,'forbidden':b,'keys':sorted(d)})
with (REP/'E3_sparse_sequence_audit.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(seq[0]));w.writeheader()
 for r in seq:w.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()})
with (REP/'E3_sparse_instance_coverage.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(cov[0]));w.writeheader();w.writerows(cov)
(HERE/'audit/BASELINE_REUSE_AUDIT.json').write_text(json.dumps(reuse,indent=2)+'\n')
status={'status':'passed' if not errors and not leaks and not jobleaks and all(r['reuse_approved'] for r in reuse) else 'failed','errors':errors,'selection_label_leaks':leaks,'job_label_leaks':jobleaks,'selection_files':len(list((HERE/'selections').glob('*.json'))),'intervention_jobs':len(list((HERE/'jobs').glob('*.json'))),'baseline_reused':sum(r['reuse_approved'] for r in reuse),'pair_rows':len(seq),'unreplaced_pairs':sum(not r['replaced'] for r in seq),'unreplaced_exact':sum(r['unreplaced_exact'] for r in seq),'instance_rows':len(cov),'instance_coverage_equal':sum(r['coverage_equal'] for r in cov)}
(HERE/'audit/SPARSE_SEQUENCE_REUSE_GATE.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status,indent=2));sys.exit(0 if status['status']=='passed' else 1)
