"""E1 audit + E2 freeze; CUDA disabled, no inference or feature extraction."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import csv,json,hashlib,pathlib,sys,time,collections,shutil,importlib.util
import numpy as np
from PIL import Image
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,LEGACY,MODEL,MAP,dump,nested_positions,legacy_modules,processor_inputs
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def csvout(p,rows):
 with pathlib.Path(p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for name in ['vendor','audit','manifests','jobs','results','logs','events','phases']:(ROOT/name).mkdir(exist_ok=True)
for src,name in [(LEGACY/'code/run_whole_video_v2.py','run_whole_video_v2.py'),(LEGACY/'code/run_val10_sota_selectors_v2.py','decode_source.py'),(LEGACY/'eval_val10_compare_source.py','eval_val10_compare_source.py'),(LEGACY/'evaluate_rel4.py','evaluate_rel4.py')]:
 with (ROOT/'vendor'/name).open('xb') as f:f.write(src.read_bytes())
rwv,ev,matcher=legacy_modules()
source=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-val10-evidence-analysis-20261212-r1')
old=json.loads((source/'source_records_val_only.json').read_text());assert len(old)==110
by={(r['method'],r['video_id']):r for r in old}
manifest=json.loads((LEGACY/'manifest.json').read_text());vs=[v for v in manifest['videos'] if v['split']=='val'];assert len(vs)==10
dump(ROOT/'manifests/val10_manifest.json',dict(videos=vs))
ann=pathlib.Path('@@CATAFRAME_ANNOTATIONS@@');rawgt=collections.defaultdict(list)
for x in csv.DictReader(ann.open()):
 if int(x['video_id']) in [v['video_id'] for v in vs]:rawgt[int(x['video_id'])].append(x)
gt={};allgt={};structure=[];hashes=[];reuse=[]
for v in vs:
 vid=v['video_id'];assert sha(v['video_path'])==v['sha256'];hashes.append(dict(kind='video',path=v['video_path'],sha256=v['sha256'],passed=True))
 aa=[];seen=set();seen_orig=set()
 for i,x in enumerate(sorted(rawgt[vid],key=lambda x:int(x['start_frame']))):
  ph=int(x['phase_id']);s=int(x['start_frame']);e=int(x['end_frame'])+1;c=MAP.get(ph,0)
  row=dict(video_id=vid,source_instance=i,original_phase=ph,class_id=c,start_frame=s,end_frame=e,start_sec=s/v['fps'],end_sec=e/v['fps'],duration_sec=(e-s)/v['fps'])
  if c:row.update(target_instance=len([a for a in aa if a['class_id']]),repeated_rel4=c in seen,repeated_original_phase=ph in seen_orig);seen.add(c);seen_orig.add(ph);structure.append(row)
  aa.append(row)
 for a,b in zip(aa,aa[1:]):assert a['end_frame']<=b['start_frame']
 allgt[vid]=aa;gt[vid]=[a for a in aa if a['class_id']]
 prompt=rwv['build_prompt'](v['duration_sec'])
 for method in ['uniform0.25fps','uniform0.5fps','uniform1fps']:
  rec=by[method,vid];assert rec['full_prompt']==prompt
  strict=json.loads(rec['raw_response'])['segments'];assert len(strict)==len(rec['segments'])
  assert all((x['phase_id'],x['start_sec'],x['end_sec'])==(y['phase_id'],y['start_sec'],y['end_sec']) for x,y in zip(strict,rec['segments']))
  a=json.loads(pathlib.Path(rec['interface_audit_path']).read_text())
  reuse.append(dict(video_id=vid,method=method,actual_k=rec['actual_k_used'],processor_resolution=a['processor_resolution'],source=str(pathlib.Path(rec['interface_audit_path']).parent/'prediction.json'),use='reference_only_non_nested_grid' if method!='uniform1fps' else ('exact_baseline_reuse_pending_cpu_tensor_equivalence' if a['processor_resolution']==[256,192] else 'requires_fixed_size_rerun'),prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
assert len(structure)==54 and sum(x['repeated_rel4'] for x in structure)==14 and sum(x['repeated_original_phase'] for x in structure)==4
dump(ROOT/'audit/gt_all_annotated_intervals.json',allgt);dump(ROOT/'audit/gt_target_instances.json',gt);csvout(ROOT/'audit/gt_structure.csv',structure)
tests=[]
for name,gs,ps,hits in [
 ('two_occurrences',[(3,10,20),(3,30,40)],[(3,10,20),(3,30,40)],2),
 ('single_prediction_cannot_match_both',[(3,10,20),(3,30,40)],[(3,10,40)],1),
 ('nonmonotonic',[(4,0,10),(1,10,20),(4,20,30)],[(4,0,10),(1,10,20),(4,20,30)],3),
 ('duplicate_prediction_only_one_match',[(3,10,20)],[(3,10,20),(3,10,20)],1)]:
 m,mat=matcher['match'](ps,gs,.25);assert len(m)==hits;(tests.append(dict(test=name,matched=len(m),expected=hits,passed=True)))
synthetic=[dict(phase_id=3,start_sec=1.,end_sec=2.),dict(phase_id=1,start_sec=2.,end_sec=3.),dict(phase_id=3,start_sec=4.,end_sec=5.)]
parsed,invalid,error=rwv['parse_segments'](json.dumps(dict(segments=synthetic)),6.)
assert [x['phase_id'] for x in parsed]==[3,1,3] and not invalid and not error
arr=ev['segments_to_frame_labels'](parsed,60,10.)
assert arr[19]==3 and arr[20]==1 and arr[39]==0 and arr[40]==3
tests.append(dict(test='parser_retains_repeats_and_left_closed_right_open_raster',passed=True))
dump(ROOT/'audit/E1_synthetic_evaluator_tests.json',tests);dump(ROOT/'audit/reuse_inventory.json',reuse)
oldrows=list(csv.DictReader((source/'gt_instance_audit.csv').open()));assert len(oldrows)==594
dump(ROOT/'audit/E1_STATUS.json',dict(target_instances=54,rel4_repeated_instances=14,same_original_phase_repeated_instances=4,merged_label_apparent_repeated_instances=10,instance_rows_reused=594,gt_sha256=sha(ann),synthetic_tests_passed=True,limitations=['No independent clinical expert confirmation of fine-grained operations or source GT semantics','Only four real original-phase recurrence instances; no causal recurrence conclusion','Coverage cannot establish sufficient operational evidence','Parser permits numeric coercion/clamping generally; raw records checked for untriggered changes']))
print('E1_PASSED structural checks; clinical semantic gate remains limited',flush=True)
# Verify actual frozen model bytes, no downloads. Every historical file hash is checked.
mm=json.loads((LEGACY/'model_files_sha256.json').read_text());modelhash=[]
for x in mm['files']:
 p=pathlib.Path(MODEL)/x['file'];h=sha(p);assert h==x['sha256'],str(p)
 modelhash.append(dict(file=x['file'],bytes=p.stat().st_size,sha256=h))
dump(ROOT/'manifests/model_files_sha256_verified.json',dict(path=MODEL,revision=None,files=modelhash,note='Exact current bytes match prior four-class frozen manifest; upstream revision not verified'))
print('MODEL_HASH_VERIFIED',len(modelhash),flush=True)
import torch,transformers,cv2
from transformers import AutoProcessor
torch.set_num_threads(2);processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
jobs=[];auditrows=[];reused=[];allselections=[]
rates=[(1.,1),(.25,4),(.125,8),(.0625,16)]
for v in vs:
 vid=v['video_id'];pool=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212/exported_1fps_jpegs')/f'vid_{vid}';meta=json.loads((pool/'meta.json').read_text());indices=meta['frame_indices'];n=len(indices)
 assert n%2==0 and indices==by['uniform1fps',vid]['sampling']['frame_indices']
 frames=np.stack([np.array(Image.open(pool/f'{i:04d}.jpg').convert('RGB')) for i in range(n)])
 assert frames.shape[1:]==(192,256,3)
 previous=set(indices)
 for rate,stride in rates:
  pos=nested_positions(n,stride);idx=[indices[i] for i in pos];assert set(idx)<=previous;previous=set(idx)
  method='nested_uniform_'+str(rate).replace('.','p')+'fps';jid=f'E2__{method}__vid{vid}';prompt=rwv['build_prompt'](v['duration_sec'])
  inputs,audit=processor_inputs(processor,frames[pos],v,idx,prompt)
  legacy_audit=json.loads(pathlib.Path(by['uniform1fps',vid]['interface_audit_path']).read_text())
  is_reuse=False
  if stride==1 and legacy_audit['processor_resolution']==[256,192]:
   default_inputs,default_audit=processor_inputs(processor,frames[pos],v,idx,prompt,do_resize=True)
   assert torch.equal(default_inputs['pixel_values_videos'],inputs['pixel_values_videos'])
   assert torch.equal(default_inputs['input_ids'],inputs['input_ids']);is_reuse=True
   reused.append(dict(job_id=jid,method=method,video_id=vid,source=str(pathlib.Path(by['uniform1fps',vid]['interface_audit_path']).parent/'prediction.json'),cpu_default_vs_fixed_pixel_tensor_bitwise_equal=True))
   del default_inputs
  selection=dict(job_id=jid,phase='E2',method=method,video_id=vid,nominal_fps=rate,stride_in_candidate_pool=stride,candidate_count=n,candidate_metadata_sha256=sha(pool/'meta.json'),candidate_pool='Frozen existing native-1fps indices; images decoded again from original video for inference',pool_positions=pos,frame_indices=idx,timestamps_sec=[i/v['fps'] for i in idx],actual_unique_k=len(idx),nested_rule='Union of stride grid from each temporal endpoint, mirrored in pool positions; sorted; even K; single central spacing exception; no padding',gt_conditioned=False,oracle_diagnostic=False)
  dump(ROOT/'manifests'/f'{jid}.json',selection);dump(ROOT/'audit'/f'{jid}__cpu_interface.json',audit)
  auditrows.append(dict(job_id=jid,video_id=vid,fps=rate,k=len(idx),grid=str(audit['video_grid_thw']),input_tokens=audit['input_token_count'],video_tokens=audit['video_token_count'],resolution='256x192',reused=is_reuse,max_gap_sec=max(np.diff(selection['timestamps_sec'])),first_time=selection['timestamps_sec'][0],last_time=selection['timestamps_sec'][-1]))
  if not is_reuse:
   job=dict(job_id=jid,phase='E2',method=method,video_id=vid,selection_path=str(ROOT/'manifests'/f'{jid}.json'),priority=0 if stride==1 else (1 if stride==4 else 2),attempt=1)
   dump(ROOT/'jobs'/f'{job["priority"]}_{jid}.json',job);jobs.append(job)
  del inputs
 print('CPU_GRID_PASSED',vid,flush=True)
dump(ROOT/'manifests/reused_predictions.json',reused);csvout(ROOT/'audit/E2_input_grid_audit.csv',auditrows)
dump(ROOT/'audit/source_data_hashes.json',dict(videos=hashes,gt_sha256=sha(ann),source_manifest_sha256=sha(LEGACY/'manifest.json'),source_predictions=[dict(path=x['source'],sha256=sha(x['source'])) for x in reuse]))
dump(ROOT/'FROZEN_PROTOCOL.json',dict(scope='Four-class val10 full videos only',model=MODEL,model_revision=None,model_sha_manifest='manifests/model_files_sha256_verified.json',dtype='bfloat16',quantization=None,frozen=True,prompt_version=rwv['PROMPT_VERSION'],space=[256,192],do_resize=False,max_new_tokens=4096,do_sample=False,temperature=None,top_p=None,top_k=None,attn_implementation='sdpa',candidate_pool='existing frozen 1fps frame_indices',initial_rates=[1.,.25,.125,.0625],withheld_rate=.03125,initial_jobs=len(jobs),exact_reused=len(reused),old_025_05='Reference only: non-nested native grids; not silently mixed with shared-pool nested main curve',budget_rule='Nested dyadic grids mirrored from both endpoints; all unique, no dropped odd frame',gate='CPU grid=K/2 x12x16 and timestamp pair encoding checked; GPU memory feasibility remains to be measured',environment=dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__,cv2=cv2.__version__)))
dump(ROOT/'CPU_GATE_PASSED.json',dict(jobs=len(jobs),reused=len(reused),gt_instances=54,all_fixed_grid=True,time=time.time(),pending='Real GPU memory feasibility'))
print('PREPARED',len(jobs),'new jobs;',len(reused),'exact legacy reuses',flush=True)
