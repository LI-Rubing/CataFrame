"""Resumable whole-video rel4 worker; no GT access; one physical GPU per worker."""
import argparse, fcntl, gc, hashlib, json, math, os, re, sys, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'code'))
import run_whole_video_v2 as rwv
import run_val10_sota_selectors_v2 as rsel
import selectors_impl as si
Q32='@@CATAFRAME_MODEL_PATH@@'
OLD=Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212')
OPTIONS=[f'{i}: {n} — {d}' for i,n,d in rwv.PHASE_DEFINITIONS]
def serial(o):
 if isinstance(o,np.ndarray):return o.tolist()
 if isinstance(o,np.generic):return o.item()
 if isinstance(o,Path):return str(o)
 if isinstance(o,torch.Tensor):return o.detach().cpu().tolist()
 raise TypeError(type(o).__name__)
def save_new(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(obj,f,indent=2,default=serial)
def pool_for(v):
 existing=OLD/'exported_1fps_jpegs'/f"vid_{v['video_id']}"
 folder=existing if v['split']=='val' and (existing/'meta.json').exists() else ROOT/'candidate_cache'/f"vid_{v['video_id']}"
 lock=ROOT/'candidate_cache'/f"vid_{v['video_id']}.lock"
 with lock.open('a') as lf:
  fcntl.flock(lf,fcntl.LOCK_EX)
  if not (folder/'meta.json').exists():
   frames,meta=rwv.sample_video_frames(v['video_path'],1.,1024,50176)
   folder.mkdir(exist_ok=True)
   for i,frame in enumerate(frames):
    with (folder/f'{i:04d}.jpg').open('xb') as f:Image.fromarray(frame).save(f,format='JPEG',quality=80)
   save_new(folder/'meta.json',meta)
  else:meta=json.loads((folder/'meta.json').read_text())
 assert int(meta['native_total_frames'])==v['n_frames'] and abs(meta['native_fps']-v['fps'])<1e-5
 assert len(set(meta['frame_indices']))==meta['actual_num_frames']
 assert all(abs(t-i/v['fps'])<.00011 for i,t in zip(meta['frame_indices'],meta['frame_timestamps_sec']))
 frames=[np.asarray(Image.open(folder/f'{i:04d}.jpg').convert('RGB')) for i in range(meta['actual_num_frames'])]
 return frames,meta

def select(job,v,frames,meta):
 method=job['method'];k=job['target_k'];cache=ROOT/'feature_cache'/f"vid_{v['video_id']}";t=time.time()
 if method=='ktv_stage1':pos,details=si.select_ktv_stage1(frames,k,cache/'dinov2.npy')
 elif method=='maxinfo_fast':pos,details=si.select_maxinfo_fast(frames,k,cache/'clip_l14_336.npy')
 elif method=='qca_hf_blip':pos,details=si.select_qca_hf_blip(frames,k,OPTIONS,cache/'blip_rel4')
 elif method=='medr_reimpl':pos,details=si.select_medr_reimpl(frames,meta['frame_timestamps_sec'],k)
 elif method=='surg_adaptive':
  import run_32b_selectors_val10 as surg
  from transformers import AutoImageProcessor,AutoModel
  proc=AutoImageProcessor.from_pretrained(surg.DINO_NAME,revision=surg.DINO_REV)
  model=AutoModel.from_pretrained(surg.DINO_NAME,revision=surg.DINO_REV).to(device='cuda:0',dtype=torch.float16).eval()
  pos=surg.select_surg_adaptive(frames,k,proc,model);details={'implementation':'unchanged prior custom baseline'}
  del proc,model
 elif method=='dafs_upstream':
  from dafs import DAFS
  from unittest.mock import patch
  original=AutoModelForImageTextToText.from_pretrained
  def sdpa(*a,**kw):kw['attn_implementation']='sdpa';return original(*a,**kw)
  with patch.object(AutoModelForImageTextToText,'from_pretrained',side_effect=sdpa):
   model=DAFS(model='Qwen/Qwen3-VL-2B-Instruct',device='cuda',model_path=rsel.Q2_PATH)
  res=model.rank(v['video_path'],'Identify all occurrences and transitions of the four target surgical phases across this entire cataract surgery video.',OPTIONS,num_frames=k)
  selected=list(map(int,res.frame_indices));details={name:getattr(res,name,None) for name in ['candidate_frame_indices','unit_frame_indices','scores','option_scores','selected_unit_indices','fps','duration','tokens_per_frame','layer_index']}
  details.update(candidate_protocol='DAFS native duration-based pool, NOT shared 1fps candidate pool',select_sec=time.time()-t)
  del model,res;gc.collect();torch.cuda.empty_cache()
  return sorted(set(selected)),details
 elif method in ['focus_blip_hf','blip_topk_hf']:
  scorer=rsel.BlipScorer();adapter=rsel.FocusBlipAdapter(scorer) if method=='focus_blip_hf' else rsel.BlipTopKAdapter(scorer)
  adapter.fps=meta['effective_fps'];pos=adapter.select(frames,k,query=OPTIONS);details=adapter.last_details
  del adapter,scorer;gc.collect();torch.cuda.empty_cache()
 elif method.startswith('uniform_match_k'):
  pos=sorted(set(int(round(x)) for x in np.linspace(0,len(frames)-1,num=min(k,len(frames)))))
  details={'matched_for':job.get('matched_for'),'candidate_protocol':'common 1fps pool'}
 else:raise ValueError(method)
 pos=sorted(set(int(i) for i in pos))
 if any(i<0 or i>=len(frames) for i in pos):raise RuntimeError('Selector returned out-of-range index')
 details['select_sec']=time.time()-t;details['pool_positions']=pos;details['candidate_count']=len(frames)
 return [int(meta['frame_indices'][p]) for p in pos],details

def enqueue_control(job,actual):
 method=f'uniform_match_k{actual}';jid=f"{job['split']}__{method}__vid{job['video_id']}";name=f"{0 if job['split']=='val' else 1}_90_{jid}.json"
 with (ROOT/'dynamic_queue.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  if any(jid in p.name for d in ['queue_pending','queue_running','queue_done','queue_failed'] for p in (ROOT/d).glob('*.json')):return
  save_new(ROOT/'queue_pending'/name,dict(job_id=jid,method=method,video_id=job['video_id'],target_k=actual,split=job['split'],matched_for=job['method']))

def interface_audit(processor,inputs,info,text):
 ids=inputs['input_ids'][0].tolist();decoded=processor.tokenizer.decode(ids,skip_special_tokens=False)
 grid=inputs['video_grid_thw'].tolist();assert len(grid)==1
 nt,nh,nw=map(int,grid[0]);n=info['actual_num_frames']
 if nt*2!=n:raise RuntimeError(f'Grid/frame mismatch {nt}*2 != {n}')
 indices=info['frame_indices'];fps=info['native_fps']
 expected=[(indices[i]+indices[i+1])/(2*fps) for i in range(0,n,2)]
 actual=[float(t) for t in re.findall(r'<([0-9]+(?:\.[0-9]+)?) seconds>',decoded)]
 if len(actual)!=len(expected) or any(a!=float(f'{b:.1f}') for a,b in zip(actual,expected)):
  raise RuntimeError(f'Timestamp mismatch actual={actual[:3]} expected={expected[:3]} length={len(actual)}/{len(expected)}')
 video_token=processor.tokenizer.convert_tokens_to_ids('<|video_pad|>');video_tokens=ids.count(video_token)
 expected_tokens=nt*nh*nw//4
 if video_tokens!=expected_tokens:raise RuntimeError(f'Video token/grid mismatch {video_tokens}/{expected_tokens}')
 if len(ids)+4096>262144:raise RuntimeError('Context budget exceeded')
 return dict(passed=True,video_grid_thw=grid,frame_count=n,unique_frames=len(set(indices)),temporal_patch_size=2,processor_resolution=[nw*16,nh*16],video_token_count=video_tokens,input_token_count=len(ids),max_position_embeddings=262144,input_ids=ids,expanded_text=decoded,timestamp_format_precision_sec=0.1,expected_temporal_patch_timestamps_sec=expected,actual_timestamp_tokens_sec=actual,original_frame_timestamps_sec=info['frame_timestamps_sec'])

def claim(gpu):
 for p in sorted((ROOT/'queue_pending').glob('*.json')):
  job=json.loads(p.read_text())
  if job['split']=='test' and not (ROOT/'VAL_INTERFACE_GATE_PASSED.json').exists():continue
  dest=ROOT/'queue_running'/f'gpu{gpu}__{p.name}'
  try:p.rename(dest);return dest,job
  except FileNotFoundError:continue
 return None,None

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--physical_gpu',type=int,required=True);a=ap.parse_args();gpu=a.physical_gpu;pid=os.getpid();count=0;fails=0
 torch.set_num_threads(4)
 status_path=ROOT/f'worker_gpu{gpu}.status.json'
 def status(state,**kwargs):
  rec=dict(physical_gpu=gpu,pid=pid,cmd=' '.join(sys.argv),state=state,completed=count,failed=fails,updated_at=time.time(),**kwargs)
  tmp=status_path.with_suffix('.tmp');tmp.write_text(json.dumps(rec,indent=2));tmp.replace(status_path)
 status('loading_32b');print(f'LOAD gpu={gpu} pid={pid}',flush=True)
 processor=AutoProcessor.from_pretrained(Q32)
 model=AutoModelForImageTextToText.from_pretrained(Q32,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa',low_cpu_mem_usage=True).eval();model.requires_grad_(False)
 print(f'LOADED gpu={gpu} pid={pid} allocatedGiB={torch.cuda.memory_allocated()/2**30:.2f}',flush=True)
 videos={v['video_id']:v for v in json.loads((ROOT/'manifest.json').read_text())['videos']}
 plan=json.loads((ROOT/'FROZEN_PLAN.json').read_text());code_hashes=json.loads((ROOT/'code_sha256.json').read_text())
 while True:
  claimed,job=claim(gpu)
  if not job:
   if any((ROOT/'queue_pending').glob('*.json')) or any((ROOT/'queue_running').glob('*.json')):
    status('waiting_gate_or_peers');time.sleep(3);continue
   break
  jid=job['job_id'];v=videos[job['video_id']];method=job['method'];attempt=int(job.get('attempt',1))
  attempt_dir=ROOT/'results'/job['split']/method/f"video_{v['video_id']}"/f'attempt_{attempt:02d}';attempt_dir.mkdir(parents=True,exist_ok=False)
  status('selecting',current_job=jid,attempt=attempt);print(f'START gpu={gpu} pid={pid} job={jid} attempt={attempt}',flush=True)
  frames_rgb=inputs=out=None
  try:
   candidate_meta=None;t_start=time.time();t0=time.time()
   if method in ['uniform1fps','uniform0.5fps','uniform0.25fps']:
    fps={'uniform1fps':1.,'uniform0.5fps':.5,'uniform0.25fps':.25}[method]
    frames_rgb,info=rwv.sample_video_frames(v['video_path'],fps,1024,50176);selected=info['frame_indices'];details={'select_sec':0.,'decode_sec':time.time()-t0,'candidate_protocol':'native whole-video uniform sampling'}
   else:
    frames,meta=pool_for(v);candidate_meta=meta
    selected,details=select(job,v,frames,meta);del frames;gc.collect()
    if len(selected)<2:raise RuntimeError(f'Method returned {len(selected)} unique frames; cannot form temporal patch. No padding.')
    frames_rgb,info=rsel.decode_specific_frames(v['video_path'],selected,max_pixels=50176)
   used=info['actual_num_frames'];info['max_pixels_per_frame']=50176;info['max_frames']=1024
   assert info['frame_indices']==selected[:used] and used==len(set(info['frame_indices']))
   drop=sorted(set(selected)-set(info['frame_indices']))
   save_new(attempt_dir/'selection.json',dict(job=job,selected_unique_frame_indices=selected,actual_used_indices=info['frame_indices'],dropped_for_even_temporal_patch=drop,actual_selected=len(selected),actual_used=used,candidate_metadata=candidate_meta,selection_details=details,query_options=OPTIONS))
   if not method.startswith('uniform') and used<job['target_k']:enqueue_control(job,used)
   prompt=rwv.build_prompt(info['duration_sec']);(attempt_dir/'prompt.txt').write_text(prompt)
   messages=[{'role':'user','content':[{'type':'video','video':frames_rgb},{'type':'text','text':prompt}]}]
   text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
   metadata=dict(fps=info['native_fps'],total_num_frames=info['native_total_frames'],frames_indices=info['frame_indices'],duration=info['duration_sec'])
   inputs=processor(text=[text],videos=[frames_rgb],video_metadata=[metadata],do_sample_frames=False,min_pixels=4096,max_pixels=50176,return_tensors='pt')
   audit=interface_audit(processor,inputs,info,text);save_new(attempt_dir/'interface_audit.json',audit)
   itok=inputs['input_ids'].shape[1];inputs={k:(val.to('cuda:0') if hasattr(val,'to') else val) for k,val in inputs.items()}
   status('inference',current_job=jid,attempt=attempt,input_tokens=itok,actual_k=used,vram_allocated_gib=torch.cuda.memory_allocated()/2**30)
   print(f'INFER gpu={gpu} pid={pid} job={jid} k={used} tokens={itok} grid={audit["video_grid_thw"]}',flush=True)
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t0=time.time()
   with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=4096,do_sample=False,temperature=None,top_p=None,top_k=None,return_dict_in_generate=True)
   torch.cuda.synchronize();gen_sec=time.time()-t0;peak=torch.cuda.max_memory_allocated()/2**30
   new=out.sequences[0,itok:];raw=processor.tokenizer.decode(new,skip_special_tokens=True);(attempt_dir/'raw_response.txt').write_text(raw)
   seg,inv,err=rwv.parse_segments(raw,info['duration_sec']);uncovered=rwv.compute_uncovered_intervals(seg,info['duration_sec'])
   rec=dict(job_id=jid,split=job['split'],video_id=v['video_id'],video_file=v['video_file'],video_sha256=v['sha256'],previous_test20_exposed=v['previous_test20_exposed'],method=method,model='Qwen/Qwen3-VL-32B-Instruct',model_path=Q32,model_revision=None,model_hash_manifest=str(ROOT/'model_files_sha256.json'),code_hashes=code_hashes,prompt_version=rwv.PROMPT_VERSION,full_prompt=prompt,sampling=info,duration_sec=info['duration_sec'],target_k=job['target_k'],actual_k_selected=len(selected),actual_k_used=used,dropped_for_even_temporal_patch=drop,selection_details=details,select_sec=details.get('select_sec',0.),input_tokens=itok,output_tokens=len(new),hit_max_new_tokens=len(new)>=4096,raw_response=raw,parse_error=err,segments=seg,invalid_segments=inv,uncovered_intervals=uncovered,uncovered_total_sec=sum(e-s for s,e in uncovered),uncovered_semantics='May be legitimate non-target; evaluate with GT only post hoc',gen_sec=gen_sec,total_sec=time.time()-t_start,peak_allocated_gib=peak,physical_gpu=gpu,worker_pid=pid,prompt_only_no_gt=True,adaptation_warning=plan['adaptation_warnings'].get(method),interface_audit_path=str(attempt_dir/'interface_audit.json'),selection_path=str(attempt_dir/'selection.json'))
   save_new(attempt_dir/'prediction.json',rec);claimed.rename(ROOT/'queue_done'/claimed.name);count+=1
   print(f'DONE gpu={gpu} job={jid} k={used} gen={gen_sec:.1f}s peak={peak:.1f}GiB segments={len(seg)} parse={err}',flush=True)
  except Exception as e:
   fails+=1;tb=traceback.format_exc();save_new(attempt_dir/'error.json',dict(job=job,error=str(e),traceback=tb,pid=pid,physical_gpu=gpu))
   claimed.rename(ROOT/'queue_failed'/f'attempt{attempt}__{claimed.name}')
   if attempt<2:
    job['attempt']=attempt+1;save_new(ROOT/'queue_pending'/claimed.name.split('__',1)[1],job)
   print(f'FAILED gpu={gpu} job={jid}: {tb}',flush=True)
  finally:
   frames_rgb=inputs=out=None;gc.collect();torch.cuda.empty_cache()
 status('finished');print(f'EXIT gpu={gpu} completed={count} failed_attempts={fails}',flush=True)
if __name__=='__main__':main()
