"""Resumable official-code PRISM stages, one visible physical GPU per worker."""
import argparse, gc, hashlib, json, os, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'deps'))
import numpy as np
import torch
from PIL import Image
from common import atomic_json, manifest, load_pool, target_k, MODEL
from prism_selector import stage1, scores_and_selection, CONFIG
from transformers import AutoImageProcessor, AutoModelForImageClassification, CLIPModel, CLIPProcessor, AutoProcessor, AutoModelForImageTextToText

CAPTION='Describe only what is visibly present in this surgical image: instruments, visible anatomy, and any directly visible action. Do not infer a named procedural phase or invent motion from a still image. Be specific and concise.'
LABEL='Extract a specific 5-6 word label for the most important visible procedural detail from this description. Return only the label. Description: '
VALID='Validate this label for an informative procedural image. Return only 1 if it describes a specific visible object interaction or procedural detail. Return only 0 if vague, uninformative, generic, or just a black/glare image. Label: '

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--stage',choices=['features','labels'],required=True);ap.add_argument('--split',choices=['val','test'],default='test');a=ap.parse_args()
 torch.set_num_threads(2);torch.cuda.set_device(0)
 _,vm=manifest(a.split);vm={vid:v for vid,v in vm.items() if v.get('split',a.split)==a.split};done=0
 def status(state,**kw):
  z=dict(time=time.time(),gpu=a.gpu,pid=os.getpid(),stage=a.stage,split=a.split,state=state,done=done,**kw)
  atomic_json(ROOT/'events'/f'{a.stage}_gpu{a.gpu}.json',z,exclusive=False);print(json.dumps(z),flush=True)
 def claim():
  for vid in sorted(vm):
   fd=ROOT/'feature_cache'/f'{a.split}_vid_{vid}';fd.mkdir(exist_ok=True,parents=True)
   marker='FEATURES_READY.json' if a.stage=='features' else 'READY.json'
   if (fd/marker).exists():continue
   if a.stage=='labels' and not (fd/'FEATURES_READY.json').exists():continue
   try:atomic_json(ROOT/'events'/f'{a.stage}_claims'/f'{a.split}_{vid}.json',dict(pid=os.getpid(),vid=vid,time=time.time()));return vid,fd
   except FileExistsError:continue
  return None,None
 def cache_path(name):return json.loads((ROOT/'events'/f'{name}_DOWNLOAD_READY.json').read_text())['path']
 status('loading')
 if a.stage=='features':
  proc=AutoImageProcessor.from_pretrained(cache_path('resnet18'),local_files_only=True)
  model=AutoModelForImageClassification.from_pretrained(cache_path('resnet18'),local_files_only=True).to('cuda:0').eval()
 else:
  proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
  model=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa').eval()
  cp=CLIPProcessor.from_pretrained(cache_path('clip_base32'),local_files_only=True)
  cm=CLIPModel.from_pretrained(cache_path('clip_base32'),local_files_only=True).to('cuda:0').eval()
 status('loaded')
 def generate(prompt,limit,image=None):
  content=[]
  if image is not None:content.append(dict(type='image',image=image))
  content.append(dict(type='text',text=prompt))
  text=proc.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
  kwargs=dict(text=[text],return_tensors='pt',padding=True)
  if image is not None:kwargs['images']=[image]
  inp=proc(**kwargs).to('cuda:0');n=inp['input_ids'].shape[1]
  with torch.inference_mode():out=model.generate(**inp,max_new_tokens=limit,do_sample=False,temperature=None,top_p=None,top_k=None)
  return proc.tokenizer.decode(out[0,n:],skip_special_tokens=True).strip()
 while True:
  vid,fd=claim()
  if vid is None:break
  t0=time.time();v=vm[vid]
  try:
   status('pool',video_id=vid);frames,meta=load_pool(vid,v)
   cached=json.loads((Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')/f'{a.split}_vid_{vid}'/'meta.json').read_text())
   assert cached['frame_indices']==meta['frame_indices']
   if a.stage=='features':
    atomic_json(fd/'meta.json',meta,exclusive=False);feats=[]
    for start in range(0,len(frames),32):
     inp=proc(images=[Image.fromarray(x) for x in frames[start:start+32]],return_tensors='pt').to('cuda:0')
     with torch.inference_mode():feats.append(model(**inp).logits.float().cpu().numpy())
     status('resnet',video_id=vid,frames_done=min(start+32,len(frames)),frames=len(frames))
    f=np.concatenate(feats);np.save(fd/'resnet_logits.npy',f);s=stage1(f,vid);atomic_json(fd/'stage1.json',s,exclusive=False)
    atomic_json(fd/'FEATURES_READY.json',dict(video_id=vid,frames=len(f),dimension=f.shape[1],filtered=len(s['filtered_numbers']),adaptive=len(s['adaptive_numbers']),sec=time.time()-t0),exclusive=False)
   else:
    f=np.load(fd/'resnet_logits.npy');s=json.loads((fd/'stage1.json').read_text());records=[]
    for j,num in enumerate(s['adaptive_numbers']):
     recpath=fd/'labels'/f'{num:04d}.json'
     if recpath.exists():rec=json.loads(recpath.read_text())
     else:
      caption=generate(CAPTION,96,Image.fromarray(frames[num-1]));label=generate(LABEL+caption,40);valid=generate(VALID+label,8)
      rec=dict(number=num,caption=caption,label=label,validation_raw=valid,valid=valid.strip()=='1')
      atomic_json(recpath,rec)
     records.append(rec);status('labels',video_id=vid,labels_done=j+1,labels_total=len(s['adaptive_numbers']))
    labels=[r['label'] for r in records if r['valid'] and r['label']]
    nums=s['filtered_numbers'];image_features=[]
    cosine=np.zeros((len(nums),len(labels)),dtype=np.float32)
    if labels and nums:
     with torch.inference_mode():
      tx=cp.tokenizer(['a photo of '+lb for lb in labels],padding=True,truncation=True,max_length=77,return_tensors='pt').to('cuda:0')
      txt=cm.get_text_features(**tx)
      if hasattr(txt,'pooler_output'):txt=txt.pooler_output
      txt=torch.nn.functional.normalize(txt,dim=-1)
      for start in range(0,len(nums),32):
       ims=[Image.fromarray(frames[i-1]) for i in nums[start:start+32]]
       px=cp(images=ims,return_tensors='pt').to('cuda:0');im=cm.get_image_features(**px)
       if hasattr(im,'pooler_output'):im=im.pooler_output
       im=torch.nn.functional.normalize(im,dim=-1)
       image_features.append((im@txt.T).float().cpu().numpy())
     cosine=np.concatenate(image_features)
    k=target_k(v['duration_sec']);positions,details=scores_and_selection(f,s,cosine,labels,k)
    idx=[int(meta['frame_indices'][i]) for i in positions];ts=[i/v['fps'] for i in idx]
    assert idx==sorted(set(idx)) and len(idx)==k and len(idx)%2==0
    audit=dict(video_id=vid,config=CONFIG,stage1=s,labels=records,score_details=details,positions=positions,actual_k=k,candidate_count=len(frames),time_sec=time.time()-t0,max_gap_sec=float(np.max(np.diff(ts))),pair_spans_sec=np.diff(np.asarray(ts).reshape(-1,2),axis=1).ravel().tolist(),read_gt=False,caption_prompt=CAPTION,label_prompt=LABEL,validation_prompt=VALID)
    atomic_json(ROOT/'audit'/f'{a.split}_vid_{vid}.json',audit,exclusive=False)
    # Only indices and protocol metadata reach the downstream inference worker.
    method='prism_official_qwen_fixedk';sp=ROOT/'selections'/f'{method}__{a.split}__vid{vid}.json'
    rec=dict(method=method,split=a.split,video_id=vid,k_budget=k,actual_k=k,frame_indices=idx,timestamps_sec=ts,oracle_diagnostic=False,selection_read_gt=False)
    atomic_json(sp,rec,exclusive=False)
    job=dict(job_id=f'{method}__{a.split}__vid{vid}',phase=f'infer_{a.split}',split=a.split,video_id=vid,method=method,selection_path=str(sp))
    atomic_json(ROOT/'jobs'/f'infer__{a.split}__vid{vid:04d}__{method}.json',job,exclusive=False)
    atomic_json(fd/'READY.json',dict(video_id=vid,actual_k=k,natural_semantic_k=details['natural_semantic_k'],labels=len(labels),selected_unanchored=details['selected_unanchored'],sec=time.time()-t0),exclusive=False)
   done+=1;status('video_done',video_id=vid)
   # Scheduling only: yield the GPU after one semantic video so ready inference streams.
   if a.stage=='labels':break
  except Exception as e:
   atomic_json(fd/f'{a.stage}_ERROR.json',dict(error=str(e),traceback=traceback.format_exc(),time=time.time()),exclusive=False)
   status('failed',video_id=vid,error=str(e));raise
  finally:gc.collect();torch.cuda.empty_cache()
 status('finished')
if __name__=='__main__':main()
