"""Verify both shared pools/Uniform controls and freeze before scoring."""
import ast,hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
from common import atomic_json,manifest,target_k,legacy_modules,MODEL
old=Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1');rows=[]
# Execute the actual official time-index assignment without its video reader.
tree=ast.parse((ROOT/'official_v008/src/_methods/time.py').read_text())
func=next(n for n in tree.body if isinstance(n,ast.FunctionDef))
stmt=next(n for n in func.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='indices_' for t in n.targets))
for split in ['val','test']:
 for v in manifest(split)[0]['videos']:
  if v.get('split',split)!=split:continue
  vid=int(v['video_id']);fd=old/'feature_cache'/f'{split}_vid_{vid}';m=json.loads((fd/'meta.json').read_text());n=len(m['frame_indices']);k=target_k(v['duration_sec'])
  import types
  obj=types.SimpleNamespace(number_of_frames=k);ns=dict(np=np,nframes=n,self=obj)
  exec(compile(ast.Module(body=[stmt],type_ignores=[]),'official_time_index_assignment','exec'),ns)
  positions=np.rint(np.linspace(0,n-1,k)).astype(int);assert np.array_equal(obj.indices_,positions)
  idx=[m['frame_indices'][i] for i in positions];src=old/'results'/f'uniform_common1fps__{split}__vid{vid}'/'attempt_01'
  r=json.loads((src/'prediction.json').read_text());a=json.loads((src/'interface_audit.json').read_text());prompt=legacy_modules()[0]['build_prompt'](v['duration_sec'])
  checks=dict(official_time_identical=True,frames=r['sampling']['frame_indices']==idx,timestamps=a['original_frame_timestamps_sec']==[i/v['fps'] for i in idx],
   prompt=r['full_prompt']==prompt==(src/'prompt.txt').read_text(),model=r['model']==MODEL,dtype=r['dtype']=='bfloat16',
   processor=a['processor_resolution']==[256,192] and r['do_resize'] is False,grid=a['video_grid_thw']==[[k//2,12,16]],pairs=a['temporal_pairs']==[idx[i:i+2] for i in range(0,k,2)],video=r['video_sha256']==v['sha256'])
  assert all(checks.values()),(split,vid,checks)
  dst=ROOT/'results'/f'uniform_common1fps__{split}__vid{vid}'/'attempt_01'
  if not dst.exists():shutil.copytree(src,dst)
  rows.append(dict(split=split,video_id=vid,checks=checks,source=str(src)))
atomic_json(ROOT/'audit/UNIFORM_REUSE.json',dict(all_pass=True,rows=rows),exclusive=False)
names=['METHOD_SPEC.md','videosum_adapter.py','feature_worker.py','coordinator.py','prepare.py','common.py','inference_worker.py','evaluate.py','audit_cpu.py','report.py']
names += [str(p.relative_to(ROOT)) for p in sorted((ROOT/'official_v008/src').rglob('*.py'))]
freeze=dict(time=time.time(),upstream='1fc094f694321b38caa15e8792e6fa41f387196a',config=dict(methods=['inception','uid','scda'],time_smoothing=0.,seed=0),new_val_jobs=30,new_test_jobs=273,uniform_reused=101,source_hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names},reads_gt=False,test_tuning=False)
if not (ROOT/'events/FREEZE.json').exists():atomic_json(ROOT/'events/FREEZE.json',freeze)
print('SOURCE_FROZEN; UNIFORM_REUSE_101_AND_OFFICIAL_TIME_PASS',flush=True)
