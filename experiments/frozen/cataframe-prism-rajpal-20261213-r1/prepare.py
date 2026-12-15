import hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import atomic_json,manifest,target_k,legacy_modules,MODEL
import numpy as np
old=Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1');audit=[]
for v in manifest('val')[0]['videos']:
 vid=int(v['video_id']);m=json.loads((old/'feature_cache'/f'val_vid_{vid}'/'meta.json').read_text());n=len(m['frame_indices']);k=target_k(v['duration_sec'])
 idx=[m['frame_indices'][i] for i in np.rint(np.linspace(0,n-1,k)).astype(int)]
 src=old/'results'/f'uniform_common1fps__val__vid{vid}'/'attempt_01';r=json.loads((src/'prediction.json').read_text());a=json.loads((src/'interface_audit.json').read_text())
 prompt=legacy_modules()[0]['build_prompt'](v['duration_sec'])
 checks=dict(frames=r['sampling']['frame_indices']==idx,timestamps=a['original_frame_timestamps_sec']==[i/v['fps'] for i in idx],
  prompt=r['full_prompt']==prompt==(src/'prompt.txt').read_text(),model=r['model']==MODEL,dtype=r['dtype']=='bfloat16',grid=a['video_grid_thw']==[[k//2,12,16]],
  processor=a['processor_resolution']==[256,192] and r['do_resize'] is False,pairs=a['temporal_pairs']==[idx[i:i+2] for i in range(0,k,2)],video=r['video_sha256']==v['sha256'])
 assert all(checks.values()),(vid,checks)
 dst=ROOT/'results'/f'uniform_common1fps__val__vid{vid}'/'attempt_01'
 if not dst.exists():shutil.copytree(src,dst)
 audit.append(dict(video_id=vid,checks=checks,source=str(src)))
atomic_json(ROOT/'audit/UNIFORM_REUSE.json',dict(all_pass=True,rows=audit),exclusive=False)
names=['METHOD_SPEC.md','prism_selector.py','prism_worker.py','common.py','inference_worker.py','evaluate.py','coordinator.py','prepare.py','audit_cpu.py','official/main_act.py','manifests/val10_manifest.json']
freeze=dict(time=time.time(),method='prism_official_qwen_fixedk',source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in names},reads_gt=False,downstream_test_started=False)
if not (ROOT/'events/FREEZE.json').exists():atomic_json(ROOT/'events/FREEZE.json',freeze)
print('UNIFORM_REUSE_10_PASS; SOURCE_FROZEN',flush=True)
