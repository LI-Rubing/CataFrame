#!/usr/bin/env python3
"""Resumable DINO visual cache or BLIP2 relevance+selection stage. No GT."""
import argparse,hashlib,json,os,pathlib,sys,time,traceback
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,DINO_NAME,DINO_PATH,DINO_REV,BLIP2_PATH,manifest,load_pool,atomic_json,legacy_modules
import numpy as np,torch
from PIL import Image
from transformers import AutoImageProcessor,AutoModel,Blip2ForImageTextRetrieval,BlipProcessor
from methods import partition_events,choose_final_frames
ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--split',choices=['val','test'],required=True);ap.add_argument('--stage',choices=['visual','semantic'],required=True);args=ap.parse_args()
# The coordinator sets CUDA_VISIBLE_DEVICES to one physical GPU. Use only cuda:0 here.
torch.set_num_threads(2); torch.cuda.set_device(0)
d,vmap=manifest(args.split);done=failed=0
def status(state,**kw):
 row=dict(time=time.time(),physical_gpu=args.gpu,visible_device=0,pid=os.getpid(),stage=args.stage,split=args.split,state=state,completed=done,failed=failed,**kw)
 atomic_json(ROOT/'events'/f'{args.stage}_gpu{args.gpu}'/f'{time.time_ns()}__{os.getpid()}__{state}.json',row)
 print('STATUS',json.dumps(row),flush=True)
def claim():
 marker='VISUAL_READY.json' if args.stage=='visual' else 'READY.json'
 for p in sorted((ROOT/'jobs').glob(f'feature__{args.split}__*.json')):
  j=json.loads(p.read_text());vid=j['video_id'];fd=ROOT/'feature_cache'/f'{args.split}_vid_{vid}'
  if (fd/marker).exists():continue
  if args.stage=='semantic' and not (fd/'VISUAL_READY.json').exists():continue
  lock=ROOT/'events'/f'{args.stage}_claims'/f'{j["job_id"]}.json';lock.parent.mkdir(exist_ok=True,parents=True)
  try:atomic_json(lock,dict(pid=os.getpid(),visible_device=0,physical_gpu=args.gpu,time=time.time(),job=j));return j
  except FileExistsError:continue
 return None
if args.stage=='visual':
 status('loading_dino')
 dproc=AutoImageProcessor.from_pretrained(DINO_PATH,local_files_only=True)
 dmodel=AutoModel.from_pretrained(DINO_PATH,local_files_only=True).to(device='cuda:0',dtype=torch.float16).eval()
 status('dino_loaded',allocated_gib=torch.cuda.memory_allocated()/2**30)
 rwv=None
else:
 rwv,_,_=legacy_modules();phase_opts=[f'{pid}: {name} — {desc}' for pid,name,desc in rwv['PHASE_DEFINITIONS']]
 status('loading_blip2')
 bproc=BlipProcessor.from_pretrained(BLIP2_PATH,local_files_only=True)
 bmodel=Blip2ForImageTextRetrieval.from_pretrained(BLIP2_PATH,local_files_only=True,torch_dtype=torch.float16).to('cuda:0').eval()
 status('blip2_loaded',allocated_gib=torch.cuda.memory_allocated()/2**30)
while True:
 j=claim()
 if j is None:break
 vid=int(j['video_id']);v=vmap[vid];fd=ROOT/'feature_cache'/f'{args.split}_vid_{vid}';fd.mkdir(parents=True,exist_ok=True);t0=time.time();frames=meta=None
 try:
  status('pool',job_id=j['job_id'],video_id=vid);frames,meta=load_pool(vid,v);atomic_json(fd/'meta.json',meta,exclusive=False)
  if args.stage=='visual':
   cls=[];pat=[];status('dino',job_id=j['job_id'],video_id=vid,frames=len(frames))
   with torch.inference_mode():
    for s in range(0,len(frames),16):
     inp=dproc(images=[Image.fromarray(x) for x in frames[s:s+16]],return_tensors='pt').to('cuda:0',dtype=torch.float16)
     out=dmodel(**inp).last_hidden_state.float();p=out[:,1:]
     if p.shape[1]!=256:raise RuntimeError(f'patch count {p.shape[1]}')
     cls.append(torch.nn.functional.normalize(out[:,0],dim=-1).half().cpu().numpy());pat.append(torch.nn.functional.normalize(p,dim=-1).half().cpu().numpy())
   cls=np.concatenate(cls,axis=0).astype(np.float16);patch=np.concatenate(pat,axis=0).reshape(len(frames),16,16,-1)
   np.save(fd/'dino_cls.npy',cls,allow_pickle=False);np.save(fd/'dino_patch.npy',patch,allow_pickle=False)
   atomic_json(fd/'VISUAL_READY.json',dict(video_id=vid,split=args.split,candidate_count=len(frames),elapsed_sec=time.time()-t0,shapes={'dino_cls':list(cls.shape),'dino_patch':list(patch.shape)},hashes={'dino_cls':hashlib.sha256((fd/'dino_cls.npy').read_bytes()).hexdigest(),'dino_patch':hashlib.sha256((fd/'dino_patch.npy').read_bytes()).hexdigest()},visible_device=0,physical_gpu=args.gpu),exclusive=False)
   done+=1;status('video_done',job_id=j['job_id'],video_id=vid,elapsed_sec=time.time()-t0)
  else:
   rel_path=fd/'blip2_itm_phase_mean.npy'
   if rel_path.exists():
    relevance=np.load(rel_path,allow_pickle=False).astype(np.float32);status('reuse_blip2_itm',job_id=j['job_id'],video_id=vid,frames=len(frames))
   else:
    rel=[];status('blip2_itm',job_id=j['job_id'],video_id=vid,frames=len(frames),queries=len(phase_opts))
    batch_size=32
    visual_batches=[]
    with torch.inference_mode():
     for s in range(0,len(frames),batch_size):
      imgs=[Image.fromarray(x) for x in frames[s:s+batch_size]]
      pix=bproc.image_processor(images=imgs,return_tensors='pt')['pixel_values'].to('cuda:0',dtype=torch.float16)
      vision_outputs=bmodel.vision_model(pixel_values=pix,return_dict=True)
      image_embeds=vision_outputs[0]
      image_attention_mask=torch.ones(image_embeds.size()[:-1],dtype=torch.long,device=image_embeds.device)
      visual_batches.append((image_embeds,image_attention_mask))
     for text in phase_opts:
      vals=[]
      for image_embeds,image_attention_mask in visual_batches:
       n=int(image_embeds.shape[0])
       tok=bproc.tokenizer([text]*n,return_tensors='pt',padding='max_length',truncation=True,max_length=35)
       input_ids=tok['input_ids'].to('cuda:0');attention_mask=tok['attention_mask'].to('cuda:0')
       image_token_index=getattr(bmodel.config,'image_token_index',None)
       if image_token_index is not None:input_ids=input_ids[:,bmodel.config.num_query_tokens:]
       query_tokens=bmodel.query_tokens.expand(n,-1,-1)
       query_attention_mask=torch.ones(query_tokens.size()[:-1],dtype=torch.long,device=query_tokens.device)
       attention_mask=torch.cat([query_attention_mask,attention_mask],dim=1)
       query_embeds=bmodel.embeddings(input_ids=input_ids,query_embeds=query_tokens)
       text_outputs=bmodel.qformer(query_embeds=query_embeds,query_length=query_tokens.shape[1],attention_mask=attention_mask,encoder_hidden_states=image_embeds,encoder_attention_mask=image_attention_mask,return_dict=True)
       text_embeds=text_outputs.last_hidden_state.to(dtype=bmodel.itm_head.weight.dtype)
       logits=bmodel.itm_head(text_embeds[:,:query_tokens.size(1),:]).mean(dim=1)
       vals.extend(torch.softmax(logits.float(),dim=-1)[:,1].cpu().tolist())
      rel.append(vals)
    del visual_batches
    relevance=np.mean(rel,axis=0).astype(np.float32);np.save(fd/'blip2_itm_phase_mean.npy',relevance,allow_pickle=False)
   cls=np.load(fd/'dino_cls.npy',allow_pickle=False).astype(np.float32);patch_np=np.load(fd/'dino_patch.npy',mmap_mode='r',allow_pickle=False);patch_full=torch.as_tensor(np.array(patch_np,copy=True),device='cuda:0',dtype=torch.float16);patch=patch_full.reshape(len(patch_full),4,4,4,4,patch_full.shape[-1]).float().mean(dim=(3,5));patch=torch.nn.functional.normalize(patch,dim=-1).half();k=int(j['target_k'])
   uniform_pos=sorted(set(int(round(x)) for x in np.linspace(0,len(cls)-1,num=min(k,len(cls)))));uniform_orig=[int(meta['frame_indices'][i]) for i in uniform_pos]
   uniform=dict(schema_version='cataframe-efs-r1',video_id=vid,split=args.split,method='uniform_common1fps',k_budget=k,k=len(uniform_pos),actual_k=len(uniform_orig),candidate_count=len(cls),pool_positions=uniform_pos,frame_indices=uniform_orig,selected_source_frame_indices=uniform_orig,timestamps_sec=[float(i/meta['native_fps']) for i in uniform_orig],temporal_pairs=[uniform_orig[i:i+2] for i in range(0,len(uniform_orig),2)],selection_details={'rule':'numpy.linspace over common 1fps pool'},gt_conditioned=False,oracle_diagnostic=False,select_sec=0.0)
   uniform_path=ROOT/'selections'/f'uniform_common1fps__{args.split}__vid{vid}.json'
   if uniform_path.exists():
    prior=json.loads(uniform_path.read_text())
    assert prior['selected_source_frame_indices']==uniform_orig,(vid,'reused uniform mismatch')
    uniform=prior
   else:atomic_json(uniform_path,uniform,exclusive=False)
   selections={'uniform_common1fps':uniform}
   status('selection',job_id=j['job_id'],video_id=vid,frames=len(cls),k=k)
   for mode,name in [('paper','efs_paper'),('local','efs_local_loss'),('shuffled','efs_local_shuffled')]:
    ts=time.time();events,trajectory,sim=partition_events(cls,patch,mode=mode,k=k,video_id=vid);pos,details=choose_final_frames(cls,relevance,events,k);orig=[int(meta['frame_indices'][i]) for i in pos]
    rec=dict(schema_version='cataframe-efs-r1',video_id=vid,split=args.split,method=name,k_budget=k,k=len(pos),actual_k=len(orig),candidate_count=len(cls),pool_positions=pos,frame_indices=orig,selected_source_frame_indices=orig,timestamps_sec=[float(i/meta['native_fps']) for i in orig],temporal_pairs=[orig[i:i+2] for i in range(0,len(orig),2)],selection_details=details,merge_count=len(trajectory),merge_trajectory=trajectory,gt_conditioned=False,oracle_diagnostic=False,feature_sources={'visual':f'{DINO_NAME}@{DINO_REV}','relevance':'BLIP2-ITM phase-mean'},select_sec=time.time()-ts)
    atomic_json(ROOT/'selections'/f'{name}__{args.split}__vid{vid}.json',rec,exclusive=False);selections[name]=rec
   atomic_json(fd/'READY.json',dict(video_id=vid,split=args.split,candidate_count=len(cls),target_k=k,elapsed_sec=time.time()-t0,selection_k={m:selections[m].get('actual_k',len(selections[m].get('frame_indices',selections[m].get('selected_source_frame_indices',[])))) for m in selections},feature_hashes={'dino_cls':hashlib.sha256((fd/'dino_cls.npy').read_bytes()).hexdigest(),'dino_patch':hashlib.sha256((fd/'dino_patch.npy').read_bytes()).hexdigest(),'blip2_itm':hashlib.sha256((fd/'blip2_itm_phase_mean.npy').read_bytes()).hexdigest()},visible_device=0,physical_gpu=args.gpu),exclusive=False)
   done+=1;status('video_done',job_id=j['job_id'],video_id=vid,elapsed_sec=time.time()-t0,selection_k={m:selections[m].get('actual_k',len(selections[m].get('frame_indices',selections[m].get('selected_source_frame_indices',[])))) for m in selections})
 except Exception as e:
  failed+=1;atomic_json(fd/f'{args.stage.upper()}_ERROR.json',dict(error=str(e),traceback=traceback.format_exc(),job=j,time=time.time()),exclusive=False);status('video_failed',job_id=j['job_id'],video_id=vid,error=str(e))
 finally:
  frames=meta=None;torch.cuda.empty_cache()
status('finished');print(f'FEATURE_WORKER_DONE stage={args.stage} completed={done} failed={failed}',flush=True)
