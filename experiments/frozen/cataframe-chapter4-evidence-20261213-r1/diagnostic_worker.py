import os,sys,pathlib,json,hashlib,time,traceback,argparse
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor,AutoModelForImageTextToText
R=pathlib.Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--rank',type=int);ap.add_argument('--world',type=int);ap.add_argument('--gpu',type=int);a=ap.parse_args()
assert os.uname().sysname=='Linux' and os.environ.get('CATAFRAME_REMOTE_RUN')=='HAPI'
torch.set_num_threads(2);torch.cuda.set_device(0)
MODEL='@@CATAFRAME_MODEL_PATH@@'
freeze=json.loads((R/'events/DIAGNOSTIC_FROZEN.json').read_text())
for p,h in freeze['hashes'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
prompt=(R/'manifests/neutral_prompt.txt').read_text()
proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
model=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa',low_cpu_mem_usage=True).eval();model.requires_grad_(False)
for path in sorted((R/'jobs').glob('*.json'))[a.rank::a.world]:
 j=json.loads(path.read_text());outpath=R/'results'/f'{j["id"]}.json'
 if outpath.exists():continue
 try:
  start=time.time();images=[Image.open(p).convert('RGB') for p in j['image_paths']]
  assert all(im.size==(256,192) for im in images)
  assert [hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in j['image_paths']]==j['image_file_sha256']
  messages=[dict(role='user',content=[dict(type='image') for im in images]+[dict(type='text',text=prompt)])]
  text=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
  inp=proc(text=[text],images=images,do_resize=False,return_tensors='pt')
  grid=inp['image_grid_thw'].tolist();assert grid==[[1,12,16]]*len(images),grid
  token_ids=inp['input_ids'][0].tolist();pixel=inp['pixel_values'].numpy();pixel_hash=hashlib.sha256(pixel.tobytes()).hexdigest()
  inp={k:v.to('cuda:0') if hasattr(v,'to') else v for k,v in inp.items()}
  with torch.inference_mode():out=model.generate(**inp,max_new_tokens=128,do_sample=False,temperature=None,top_p=None,top_k=None)
  new=out[0,len(token_ids):];raw=proc.tokenizer.decode(new,skip_special_tokens=True)
  label=None;error=None
  try:
   obj=json.loads(raw);value=obj['label'];assert type(value) is int and value in [1,2,3,4] or value in ['other','undecidable'];label=value
  except Exception as e:error=str(e)
  rec=dict(id=j['id'],mode=j['mode'],model=MODEL,dtype='bfloat16',quantization=None,do_sample=False,max_new_tokens=128,full_prompt=prompt,expanded_prompt=text,input_ids=token_ids,image_grid_thw=grid,image_file_sha256=j['image_file_sha256'],pixel_tensor_sha256=pixel_hash,job_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),raw_response=raw,parsed_label=label,parse_error=error,output_token_count=len(new),hit_max_new_tokens=len(new)>=128,physical_gpu=a.gpu,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),cuda_device_name=torch.cuda.get_device_name(0),cuda_uuid=str(getattr(torch.cuda.get_device_properties(0),'uuid','unavailable')),worker_pid=os.getpid(),elapsed_sec=time.time()-start,read_gt=False,resolution=[256,192],do_resize=False)
  tmp=outpath.with_suffix('.tmp');tmp.write_text(json.dumps(rec,indent=2,ensure_ascii=False));tmp.rename(outpath)
  print('DONE',j['id'],label,'parse_error',error,flush=True)
 except Exception as e:
  (R/'events'/f'ERROR_{j["id"]}.json').write_text(json.dumps(dict(job=j,error=str(e),traceback=traceback.format_exc()),indent=2));print(traceback.format_exc(),flush=True)
print('WORKER_COMPLETE',a.rank,flush=True)
