#!/usr/bin/env python3
"""One frozen 32B worker. Selection-only input; no GT is read."""
import argparse,json,os,pathlib,sys,time,gc,traceback,hashlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,MODEL,manifest,load_functions,processor_inputs,atomic_json,legacy_modules
import numpy as np,torch,cv2
from transformers import AutoProcessor,AutoModelForImageTextToText
ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--split',choices=['val','test'],required=True);args=ap.parse_args()
torch.set_num_threads(2);cv2.setNumThreads(2);gpu=args.gpu;pid=os.getpid();done=failed=0
d,vmap=manifest(args.split);rwv,_,_=legacy_modules();dec=load_functions(ROOT/'vendor/decode_source.py');dec['cv2']=cv2
def status(state,**kw):
 row=dict(time=time.time(),physical_gpu=gpu,pid=pid,phase=f'infer_{args.split}',state=state,completed=done,failed=failed,**kw)
 atomic_json(ROOT/'events'/f'infer_gpu{gpu}'/f'{time.time_ns()}__{pid}__{state}.json',row)
 print('STATUS',json.dumps(row),flush=True)

cohort_mark=ROOT/'events'/f'INFERENCE_COHORT_{args.split}.json'
owner_token=os.environ.get('CATAFRAME_INFERENCE_COHORT')
if cohort_mark.exists() and not owner_token:
 status('waiting_existing_cohort');print('SECONDARY_COHORT_WAIT',flush=True)
 while cohort_mark.exists():time.sleep(2)
 status('secondary_cohort_done');print('SECONDARY_COHORT_EXIT_WITHOUT_LOAD',flush=True);raise SystemExit(0)
def claim():
 for p in sorted((ROOT/'jobs').glob(f'infer__{args.split}__*.json')):
  j=json.loads(p.read_text());od=ROOT/'results'/j['job_id']
  if list(od.glob('attempt_*/prediction.json')):continue
  for attempt in (1,2):
   ad=od/f'attempt_{attempt:02d}'
   if (ad/'error.json').exists():continue
   lock=ROOT/'events/inference_claims'/f'{j["job_id"]}__attempt{attempt}.json';lock.parent.mkdir(exist_ok=True,parents=True)
   try:atomic_json(lock,dict(pid=pid,gpu=gpu,time=time.time(),job=j,attempt=attempt));return j,attempt
   except FileExistsError:break
 return None,None
def unfinished():
 for p in (ROOT/'jobs').glob(f'infer__{args.split}__*.json'):
  j=json.loads(p.read_text());od=ROOT/'results'/j['job_id']
  if not list(od.glob('attempt_*/prediction.json')) and not (od/'attempt_02/error.json').exists():return True
 return False
status('loading_32b')
processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
model=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa',low_cpu_mem_usage=True).eval();model.requires_grad_(False)
status('loaded_32b',allocated_gib=torch.cuda.memory_allocated()/2**30)
while True:
 j,attempt=claim()
 if j is None:
  if unfinished():time.sleep(1);continue
  if os.environ.get('CATAFRAME_WAIT_FOR_NEW')=='1':
   ready=len(list((ROOT/'feature_cache').glob(f'{args.split}_vid_*/READY.json')))
   target=len([v for v in d['videos'] if v.get('split',args.split)==args.split])
   expected=int(os.environ.get('CATAFRAME_EXPECTED_PREDICTIONS','0'))
   global_done=0
   if expected:
    for jp in (ROOT/'jobs').glob(f'infer__{args.split}__*.json'):
     jj=json.loads(jp.read_text());global_done+=int(bool(list((ROOT/'results'/jj['job_id']).glob('attempt_*/prediction.json'))))
   if ready<target or (expected and global_done<expected):time.sleep(2);continue
  break
 jid=j['job_id'];v=vmap[int(j['video_id'])];ad=ROOT/'results'/jid/f'attempt_{attempt:02d}';ad.mkdir(parents=True,exist_ok=False);tstart=time.perf_counter()
 frames=inputs=out=None
 try:
  selpath=pathlib.Path(j['selection_path']);sel=json.loads(selpath.read_text());idx=sel.get('frame_indices',sel.get('selected_source_frame_indices'));assert idx is not None
  idx=sorted(set(int(x) for x in idx));
  if len(idx)%2 and len(idx)>2:idx=idx[:-1]
  atomic_json(ad/'selection.json',sel,exclusive=False);status('decoding',job_id=jid,video_id=v['video_id'],method=j['method'],actual_k=len(idx),attempt=attempt)
  t=time.perf_counter();frames,info=dec['decode_specific_frames'](v['video_path'],idx,max_pixels=50176);decode_sec=time.perf_counter()-t
  assert info['frame_indices']==idx and info['actual_num_frames']==len(idx) and info['resized_resolution']==[256,192]
  prompt=rwv['build_prompt'](v['duration_sec']);(ad/'prompt.txt').write_text(prompt)
  t=time.perf_counter();inputs,audit=processor_inputs(processor,frames,v,idx,prompt);processor_sec=time.perf_counter()-t
  atomic_json(ad/'interface_audit.json',audit,exclusive=False);assert audit['frame_count']==len(idx)
  itok=audit['input_token_count'];inputs={k:(x.to('cuda:0') if hasattr(x,'to') else x) for k,x in inputs.items()}
  status('inference',job_id=jid,video_id=v['video_id'],method=j['method'],actual_k=len(idx),tokens=itok,attempt=attempt)
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
  with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=4096,do_sample=False,temperature=None,top_p=None,top_k=None,return_dict_in_generate=True)
  torch.cuda.synchronize();gen_sec=time.perf_counter()-t;peak=torch.cuda.max_memory_allocated()/2**30
  new=out.sequences[0,itok:];raw=processor.tokenizer.decode(new,skip_special_tokens=True);(ad/'raw_response.txt').write_text(raw)
  segments,invalid,error=rwv['parse_segments'](raw,v['duration_sec']);uncov=rwv['compute_uncovered_intervals'](segments,v['duration_sec'])
  info.update(max_frames=1024,max_pixels_per_frame=50176,actual_processor_resolution=[256,192],nominal_fps=sel.get('k_budget')/v['duration_sec'])
  rec=dict(job_id=jid,phase=j['phase'],split=args.split,video_id=v['video_id'],method=j['method'],video_sha256=v['sha256'],model=MODEL,model_revision=None,dtype='bfloat16',frozen=True,quantization=None,prompt_version=rwv['PROMPT_VERSION'],full_prompt=prompt,sampling=info,target_k=sel.get('k_budget'),actual_k_used=len(idx),input_tokens=itok,output_tokens=len(new),hit_max_new_tokens=len(new)>=4096,raw_response=raw,parse_error=error,segments=segments,invalid_segments=invalid,uncovered_intervals=uncov,decode_sec=decode_sec,processor_sec=processor_sec,gen_sec=gen_sec,total_sec=time.perf_counter()-tstart,peak_allocated_gib=peak,physical_gpu=gpu,worker_pid=pid,selection_sha256=hashlib.sha256(selpath.read_bytes()).hexdigest(),selection_path=str(selpath),read_gt=False,oracle_diagnostic=sel.get('oracle_diagnostic',False),feature_model_calls=0,do_resize=False,do_sample_frames=False)
  atomic_json(ad/'prediction.json',rec,exclusive=False);done+=1;status('job_done',job_id=jid,actual_k=len(idx),gen_sec=gen_sec,peak_gib=peak,parse_error=error,segments=len(segments),attempt=attempt)
 except Exception as e:
  failed+=1;atomic_json(ad/'error.json',dict(job=j,pid=pid,gpu=gpu,attempt=attempt,error=str(e),traceback=traceback.format_exc()),exclusive=False);status('job_failed',job_id=jid,error=str(e),attempt=attempt)
 finally:
  frames=inputs=out=new=None;gc.collect();torch.cuda.empty_cache()
status('finished');print(f'INFERENCE_WORKER_DONE completed={done} failed={failed}',flush=True)
