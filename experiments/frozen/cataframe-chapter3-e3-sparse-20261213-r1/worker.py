"""One real frozen-32B GPU worker; reads no GT or diagnostic labels."""
import argparse,os,sys,pathlib,json,time,gc,traceback,hashlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,MODEL,dump,legacy_modules,load_functions,processor_inputs
import numpy as np
import torch,cv2
from transformers import AutoProcessor,AutoModelForImageTextToText
ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--phase',required=True);args=ap.parse_args()
gpu=args.gpu;phase=args.phase;pid=os.getpid();done=0;failed=0
torch.set_num_threads(2);cv2.setNumThreads(2)
def status(state,**kw):
 row=dict(time=time.time(),physical_gpu=gpu,pid=pid,phase=phase,state=state,completed=done,failed_attempts=failed,command=[sys.executable,*sys.argv],**kw)
 dump(ROOT/'events'/f'gpu{gpu}'/f'{time.time_ns()}__{pid}__{state}.json',row)
 print('STATUS',json.dumps(row),flush=True)
def claim():
 for f in sorted((ROOT/'jobs').glob('*.json')):
  j=json.loads(f.read_text())
  if j['phase']!=phase:continue
  jobroot=ROOT/'results'/j['job_id']
  if list(jobroot.glob('attempt_*/prediction.json')):continue
  for attempt in [1,2]:
   ad=jobroot/f'attempt_{attempt:02d}'
   if (ad/'error.json').exists():continue
   lock=ROOT/'events/claims'/f'{j["job_id"]}__attempt{attempt}.json'
   lock.parent.mkdir(exist_ok=True,parents=True)
   try:dump(lock,dict(pid=pid,gpu=gpu,time=time.time(),job=j,attempt=attempt));return j,attempt
   except FileExistsError:break
 return None,None
def unfinished():
 for f in (ROOT/'jobs').glob('*.json'):
  j=json.loads(f.read_text())
  if j['phase']!=phase:continue
  r=ROOT/'results'/j['job_id']
  if not list(r.glob('attempt_*/prediction.json')) and not (r/'attempt_02/error.json').exists():return True
 return False
assert (ROOT/'CPU_GATE_PASSED.json').exists()
videos={v['video_id']:v for v in json.loads((ROOT/'manifests/val10_manifest.json').read_text())['videos']}
rwv,_,_=legacy_modules();dec=load_functions(ROOT/'vendor/decode_source.py');dec['cv2']=cv2
code_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.glob('*.py')}
status('loading_32b')
processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
model=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa',low_cpu_mem_usage=True).eval()
model.requires_grad_(False)
assert all(not p.requires_grad for p in model.parameters())
status('loaded_32b',allocated_gib=torch.cuda.memory_allocated()/2**30,device=str(torch.cuda.get_device_properties(0)))
while True:
 job,attempt=claim()
 if job is None:
  if unfinished():time.sleep(1);continue
  break
 jid=job['job_id'];v=videos[job['video_id']];ad=ROOT/'results'/jid/f'attempt_{attempt:02d}';ad.mkdir(parents=True,exist_ok=False)
 frames=inputs=out=None;tstart=time.perf_counter()
 try:
  selpath=pathlib.Path(job['selection_path']);selection=json.loads(selpath.read_text());indices=selection.get('frame_indices',selection.get('selected_source_frame_indices'))
  assert indices is not None
  dump(ad/'selection.json',selection);status('decoding',job_id=jid,video_id=v['video_id'],method=job['method'],actual_k=len(indices),attempt=attempt)
  t=time.perf_counter();frames,info=dec['decode_specific_frames'](v['video_path'],indices,max_pixels=50176);decode_sec=time.perf_counter()-t
  assert info['frame_indices']==indices and info['actual_num_frames']==len(indices) and info['resized_resolution']==[256,192]
  prompt=rwv['build_prompt'](v['duration_sec']);(ad/'prompt.txt').write_text(prompt)
  t=time.perf_counter();inputs,audit=processor_inputs(processor,frames,v,indices,prompt);processor_sec=time.perf_counter()-t
  dump(ad/'interface_audit.json',audit)
  assert audit['frame_count']==len(indices)
  itok=audit['input_token_count'];inputs={k:(x.to('cuda:0') if hasattr(x,'to') else x) for k,x in inputs.items()}
  status('inference',job_id=jid,video_id=v['video_id'],method=job['method'],actual_k=len(indices),tokens=itok,grid=audit['video_grid_thw'],allocated_gib=torch.cuda.memory_allocated()/2**30,attempt=attempt)
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
  with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=4096,do_sample=False,temperature=None,top_p=None,top_k=None,return_dict_in_generate=True)
  torch.cuda.synchronize();gen_sec=time.perf_counter()-t;peak=torch.cuda.max_memory_allocated()/2**30
  new=out.sequences[0,itok:];raw=processor.tokenizer.decode(new,skip_special_tokens=True)
  with (ad/'raw_response.txt').open('x') as f:f.write(raw)
  segments,invalid,error=rwv['parse_segments'](raw,v['duration_sec']);uncovered=rwv['compute_uncovered_intervals'](segments,v['duration_sec'])
  info.update(max_frames=1024,max_pixels_per_frame=50176,actual_processor_resolution=[256,192],nominal_fps=selection.get('nominal_fps'))
  rec=dict(job_id=jid,phase=phase,split='val',video_id=v['video_id'],method=job['method'],video_sha256=v['sha256'],model=MODEL,model_revision=None,model_hash_manifest=str(ROOT/'manifests/model_files_sha256_verified.json'),dtype='bfloat16',frozen=True,quantization=None,prompt_version=rwv['PROMPT_VERSION'],full_prompt=prompt,sampling=info,actual_k_used=len(indices),input_tokens=itok,output_tokens=len(new),hit_max_new_tokens=len(new)>=4096,raw_response=raw,parse_error=error,segments=segments,invalid_segments=invalid,uncovered_intervals=uncovered,decode_sec=decode_sec,processor_sec=processor_sec,gen_sec=gen_sec,total_sec=time.perf_counter()-tstart,peak_allocated_gib=peak,physical_gpu=gpu,worker_pid=pid,code_hashes=code_hashes,selection_sha256=hashlib.sha256(selpath.read_bytes()).hexdigest(),selection_path=str(selpath),read_gt=False,oracle_diagnostic=selection.get('oracle_diagnostic',False),feature_model_calls=0,do_resize=False,do_sample_frames=False)
  dump(ad/'prediction.json',rec);done+=1;status('job_done',job_id=jid,actual_k=len(indices),gen_sec=gen_sec,peak_gib=peak,parse_error=error,segments=len(segments))
 except Exception as e:
  failed+=1;dump(ad/'error.json',dict(job=job,pid=pid,gpu=gpu,attempt=attempt,error=str(e),traceback=traceback.format_exc(),no_auto_resolution_or_temporal_fallback=True));status('job_failed',job_id=jid,error=str(e),attempt=attempt);print(traceback.format_exc(),flush=True)
 finally:
  frames=inputs=out=new=None;gc.collect();torch.cuda.empty_cache()
status('finished')
