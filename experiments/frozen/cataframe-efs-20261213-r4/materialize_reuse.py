import hashlib,json,pathlib,shutil
from common import ROOT,manifest,atomic_json
srcroot=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1')
d,_=manifest('val'); reused=[]; pending=[]
for v in d['videos']:
 if v.get('split','val')!='val': continue
 vid=int(v['video_id'])
 our=ROOT/'selections'/f'efs_local_mmr__val__vid{vid}.json'
 paper=srcroot/'selections'/f'efs_paper__val__vid{vid}.json'
 a=json.loads(our.read_text()); b=json.loads(paper.read_text())
 if a['frame_indices']!=b['frame_indices']:
  pending.append(vid);continue
 src=srcroot/'results'/f'efs_paper__val__vid{vid}'/'attempt_01'
 dst=ROOT/'results'/f'efs_local_mmr__val__vid{vid}'/'attempt_01'
 dst.mkdir(parents=True,exist_ok=False)
 for name in ['raw_response.txt','prompt.txt','interface_audit.json']:
  if (src/name).exists(): shutil.copy2(src/name,dst/name)
 r=json.loads((src/'prediction.json').read_text())
 r['job_id']=f'efs_local_mmr__val__vid{vid}'
 r['method']='efs_local_mmr'
 r['selection_path']=str(our)
 r['selection_sha256']=hashlib.sha256(our.read_bytes()).hexdigest()
 r['reuse_audit']={'reused':True,'source_method':'efs_paper','source_video_id':vid,
   'frame_indices_exact_match':True,'model_input_recomputed':False,
   'reason':'identical ordered frame indices, prompt, model and decoding protocol'}
 atomic_json(dst/'prediction.json',r,exclusive=False)
 shutil.copy2(our,dst/'selection.json')
 reused.append(vid)
atomic_json(ROOT/'events'/'VAL_REUSE_AUDIT.json',{'reused_video_ids':reused,'pending_video_ids':pending},exclusive=False)
print(json.dumps({'reused_video_ids':reused,'pending_video_ids':pending}))
