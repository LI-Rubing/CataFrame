"""Official VideoSum descriptors and clustering; only shared unlabeled frames."""
import argparse,gc,hashlib,importlib.util,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'deps'),str(ROOT)]
import numpy as np
import torch
from common import atomic_json,manifest,load_pool,target_k
from videosum_adapter import scda_descriptor,select,namespace,CONFIG
METHODS=['inception','uid','scda']

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,required=True);ap.add_argument('--split',choices=['val','test'],required=True);a=ap.parse_args()
 torch.set_num_threads(2);torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 namespace()['faiss'].omp_set_num_threads(2)
 _,vm=manifest(a.split);vm={vid:v for vid,v in vm.items() if v.get('split',a.split)==a.split};done=0
 def status(state,**kw):
  z=dict(time=time.time(),gpu=a.gpu,visible_device=0,pid=os.getpid(),split=a.split,state=state,done=done,**kw)
  atomic_json(ROOT/'events'/f'feature_gpu{a.gpu}.json',z,exclusive=False);print(json.dumps(z),flush=True)
 def claim():
  for vid in sorted(vm):
   fd=ROOT/'feature_cache'/f'{a.split}_vid_{vid}';fd.mkdir(exist_ok=True,parents=True)
   if (fd/'READY.json').exists():continue
   try:atomic_json(ROOT/'events/features_claims'/f'{a.split}_{vid}.json',dict(pid=os.getpid(),time=time.time(),video_id=vid));return vid,fd
   except FileExistsError:continue
  return None,None
 status('loading_inception')
 provenance=json.loads((ROOT/'events/WEIGHTS_READY.json').read_text());weights=Path(provenance['path'])
 assert hashlib.sha256(weights.read_bytes()).hexdigest()==provenance['sha256'] and provenance['sha256'].startswith('6726825d')
 spec=importlib.util.spec_from_file_location('videosum_official_inception',ROOT/'official_v008/src/inception.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 module.load_state_dict_from_url=lambda url,**kwargs:torch.load(weights,map_location='cpu',weights_only=True)
 model=module.InceptionV3(output_vector=False).to('cuda:0').eval()
 status('loaded_inception')
 while True:
  vid,fd=claim()
  if vid is None:break
  v=vm[vid];started=time.perf_counter()
  try:
   if not (fd/'FEATURES_READY.json').exists():
    status('decoding',video_id=vid);frames,meta=load_pool(vid,v)
    old=json.loads((Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')/f'{a.split}_vid_{vid}'/'meta.json').read_text())
    assert meta['frame_indices']==old['frame_indices'];atomic_json(fd/'meta.json',meta,exclusive=False)
    vectors=[];descriptors=[]
    for s in range(0,len(frames),24):
     inp=torch.from_numpy(np.stack(frames[s:s+24])).permute(0,3,1,2).to('cuda:0',dtype=torch.float32)/255.
     with torch.inference_mode():
      output=model(inp)[0];pooled=torch.nn.functional.adaptive_avg_pool2d(output,(1,1)).flatten(1).cpu().numpy();tensors=output.cpu().numpy()
     assert tensors.shape[1:]==(2048,8,8)
     vectors.append(pooled);descriptors.extend(scda_descriptor(t) for t in tensors)
     status('features',video_id=vid,frames_done=min(s+24,len(frames)),total_frames=len(frames))
    vec=np.concatenate(vectors).astype(np.float32);desc=np.asarray(descriptors,dtype=np.float32)
    np.save(fd/'inception.npy',vec);np.save(fd/'scda.npy',desc)
    atomic_json(fd/'FEATURES_READY.json',dict(video_id=vid,candidates=len(vec),feature_sec=time.perf_counter()-started,shapes=[list(vec.shape),list(desc.shape)],weights_sha256=provenance['sha256'],hashes={n:hashlib.sha256((fd/n).read_bytes()).hexdigest() for n in ['inception.npy','scda.npy']}),exclusive=False)
    del frames,inp,output,tensors
   else:meta=json.loads((fd/'meta.json').read_text());vec=np.load(fd/'inception.npy');desc=np.load(fd/'scda.npy')
   k=target_k(v['duration_sec']);completed=[]
   for method in METHODS:
    name='videosum_'+method;sp=ROOT/'selections'/f'{name}__{a.split}__vid{vid}.json'
    if not sp.exists():
     status('clustering',video_id=vid,method=name,k=k)
     positions,details=select(method,desc if method=='scda' else vec,k)
     details.pop('method',None)
     dist=details.pop('distance');dp=ROOT/'audit/distances'/f'{name}__{a.split}__vid{vid}.npy';dp.parent.mkdir(exist_ok=True,parents=True);np.save(dp,dist)
     idx=[int(meta['frame_indices'][i]) for i in positions];ts=[i/v['fps'] for i in idx]
     assert len(idx)==len(set(idx))==k and idx==sorted(idx) and k%2==0
     audit=dict(method=name,split=a.split,video_id=vid,pool_count=len(vec),target_k=k,actual_k=k,selection_read_gt=False,
       max_gap_sec=float(np.max(np.diff(ts))),pair_spans_sec=np.diff(np.asarray(ts).reshape(-1,2),axis=1).ravel().tolist(),
       distance_path=str(dp),distance_sha256=hashlib.sha256(dp.read_bytes()).hexdigest(),**details)
     # Avoid a duplicate key when attaching official method metadata.
     audit['method']=name
     atomic_json(ROOT/'audit'/f'{name}__{a.split}__vid{vid}.json',audit,exclusive=False)
     rec=dict(method=name,split=a.split,video_id=vid,k_budget=k,actual_k=k,frame_indices=idx,timestamps_sec=ts,oracle_diagnostic=False,selection_read_gt=False)
     atomic_json(sp,rec)
    job=dict(job_id=f'{name}__{a.split}__vid{vid}',phase=f'infer_{a.split}',split=a.split,video_id=vid,method=name,selection_path=str(sp))
    jp=ROOT/'jobs'/f'infer__{a.split}__vid{vid:04d}__{name}.json'
    if not jp.exists():atomic_json(jp,job)
    completed.append(name)
   atomic_json(fd/'READY.json',dict(video_id=vid,split=a.split,methods=completed,actual_k=k,resume_sec=time.perf_counter()-started),exclusive=False)
   done+=1;status('video_done',video_id=vid)
  except Exception as e:
   atomic_json(fd/'ERROR.json',dict(error=str(e),traceback=traceback.format_exc(),time=time.time()),exclusive=False);status('failed',video_id=vid,error=str(e));raise
  finally:gc.collect();torch.cuda.empty_cache()
 status('finished')
if __name__=='__main__':main()
