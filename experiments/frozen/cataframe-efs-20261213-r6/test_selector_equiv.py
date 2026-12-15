import json,pathlib,sys,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,BLIP2_PATH,DINO_PATH
from methods import partition_events,choose_final_frames
import numpy as np,torch
from PIL import Image
from transformers import BlipProcessor,Blip2ForImageTextRetrieval
r=ROOT;fd=r/'feature_cache/val_vid_350';meta=json.loads((fd/'meta.json').read_text());cls=np.load(fd/'dino_cls.npy').astype(np.float32);rel=np.load(fd/'blip2_itm_phase_mean.npy');pat16=np.load(fd/'dino_patch.npy',mmap_mode='r');pat_np=torch.as_tensor(np.array(pat16,copy=True)).reshape(len(pat16),4,4,4,4,pat16.shape[-1]).mean(dim=(3,5));pat_np=torch.nn.functional.normalize(pat_np,dim=-1).numpy()
results={}
for mode in ('paper','local','shuffled'):
 ev,tr,_=partition_events(cls,pat_np,mode=mode,k=62,video_id=350);pos,_=choose_final_frames(cls,rel,ev,62);results[('cpu',mode)]=(pos,tr)
patch_gpu=torch.as_tensor(pat_np,device='cuda:0',dtype=torch.float16)
for mode in ('paper','local','shuffled'):
 ev,tr,_=partition_events(cls,patch_gpu,mode=mode,k=62,video_id=350);pos,_=choose_final_frames(cls,rel,ev,62);results[('gpu',mode)]=(pos,tr)
for mode in ('paper','local','shuffled'):
 cp,ct=results[('cpu',mode)];gp,gt=results[('gpu',mode)];print('SELECTOR_POSITION_EQUIV',mode,cp==gp,flush=True)
 maxdiff=max(abs(a['total_cost']-b['total_cost']) for a,b in zip(ct,gt));print('SELECTOR_EQUIV',mode,'positions',len(gp),'merges',len(gt),'max_cost_diff',maxdiff,flush=True)
# Exact internal BLIP2 equivalence on the completed video.
frames=[np.asarray(Image.open('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212/exported_1fps_jpegs/vid_350/'+f'{i:04d}.jpg').convert('RGB')) for i in range(meta['actual_num_frames'])]
proc=BlipProcessor.from_pretrained(BLIP2_PATH,local_files_only=True);model=Blip2ForImageTextRetrieval.from_pretrained(BLIP2_PATH,local_files_only=True,torch_dtype=torch.float16).to('cuda:0').eval()
from common import legacy_modules
rwv,_,_=legacy_modules();texts=[f'{pid}: {name} — {desc}' for pid,name,desc in rwv['PHASE_DEFINITIONS']]
visual=[];bs=32
with torch.inference_mode():
 for s in range(0,len(frames),bs):
  pix=proc.image_processor(images=[Image.fromarray(x) for x in frames[s:s+bs]],return_tensors='pt')['pixel_values'].to('cuda:0',dtype=torch.float16)
  vo=model.vision_model(pixel_values=pix,return_dict=True);ie=vo[0];ia=torch.ones(ie.size()[:-1],dtype=torch.long,device=ie.device);visual.append((ie,ia))
 vals=[]
 for text in texts:
  out=[]
  for ie,ia in visual:
   n=ie.shape[0];tok=proc.tokenizer([text]*n,return_tensors='pt',padding='max_length',truncation=True,max_length=35);ids=tok['input_ids'].to('cuda:0');am=tok['attention_mask'].to('cuda:0');idx=getattr(model.config,'image_token_index',None)
   if idx is not None:ids=ids[:,model.config.num_query_tokens:]
   q=model.query_tokens.expand(n,-1,-1);qm=torch.ones(q.size()[:-1],dtype=torch.long,device=q.device);am=torch.cat([qm,am],dim=1);qe=model.embeddings(input_ids=ids,query_embeds=q);to=model.qformer(query_embeds=qe,query_length=q.shape[1],attention_mask=am,encoder_hidden_states=ie,encoder_attention_mask=ia,return_dict=True);te=to.last_hidden_state.to(dtype=model.itm_head.weight.dtype);logits=model.itm_head(te[:,:q.size(1),:]).mean(1);out.extend(torch.softmax(logits.float(),dim=-1)[:,1].cpu().tolist())
  vals.append(out)
 newrel=np.mean(vals,axis=0).astype(np.float32);diff=np.abs(newrel-rel);print('BLIP2_EQUIV max_abs',float(diff.max()),'mean_abs',float(diff.mean()),'n',len(rel),flush=True)
