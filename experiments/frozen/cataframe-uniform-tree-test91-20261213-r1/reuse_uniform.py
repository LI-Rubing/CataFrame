#!/usr/bin/env python3
"""Exact input/protocol reuse audit; GT and model responses not used to select frames."""
import json,pathlib,sys,hashlib,shutil,re
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,legacy_modules,atomic_json
OLD=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1')
freeze=json.loads((ROOT/'events/TEST_FREEZE.json').read_text());audits=json.loads((ROOT/'audit/SELECTION_AUDIT.json').read_text());by={r['video_id']:r for r in audits}
rwv=legacy_modules()[0];rows=[]
for f in ['common.py','inference_worker.py','vendor/decode_source.py','vendor/run_whole_video_v2.py']:
 assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==hashlib.sha256((OLD/f).read_bytes()).hexdigest(),f
for v in manifest('test')[0]['videos']:
 if v.get('split','test')!='test':continue
 vid=v['video_id'];a=by[vid];idx=a['full_uniform_indices'];k=len(idx)
 old=OLD/'results'/f'uniform_common1fps__test__vid{vid}'/'attempt_01';r=json.loads((old/'prediction.json').read_text());ia=json.loads((old/'interface_audit.json').read_text());prompt=rwv['build_prompt'](v['duration_sec']);times=[x/v['fps'] for x in idx]
 expected_ts=[round((times[i]+times[i+1])/2,1) for i in range(0,k,2)]
 checks=dict(indices_exact=r['sampling']['frame_indices']==idx,timestamps_exact=r['sampling']['frame_timestamps_sec']==times,model_exact=r['model']=='@@CATAFRAME_MODEL_PATH@@',dtype_bf16=r['dtype']=='bfloat16',prompt_exact=prompt==r['full_prompt']==(old/'prompt.txt').read_text(),prompt_version=r['prompt_version']=='whole_video_rel4_v2_20261212',video_sha_exact=r['video_sha256']==v['sha256'],k_exact=r['actual_k_used']==k,grid_exact=ia['video_grid_thw']==[[k//2,12,16]],pair_timestamp_tokens_exact=ia['actual_timestamp_tokens_sec']==expected_ts,pairs_exact=ia['temporal_pairs']==[idx[i:i+2] for i in range(0,k,2)],resolution_exact=ia['processor_resolution']==r['sampling']['resized_resolution']==[256,192],resize_false=r['do_resize'] is False and ia['do_resize'] is False,no_gt=r['read_gt'] is False,decoding_source_exact=True)
 passed=all(checks.values());rows.append(dict(video_id=vid,checks=checks,pass_=passed,source=str(old),prediction_sha256=hashlib.sha256((old/'prediction.json').read_bytes()).hexdigest()))
 if not passed:raise RuntimeError(f'reuse mismatch {vid}: {checks}')
 dest=ROOT/'results'/f'uniform_common1fps__test__vid{vid}'/'attempt_01'
 if not (dest/'prediction.json').exists():
  dest.mkdir(parents=True,exist_ok=True)
  r['reuse_audit']=dict(source=str(old),passed=True,checks=checks,model_input_recomputed=False,source_code_exact=True)
  atomic_json(dest/'prediction.json',r)
  for name in ['prompt.txt','raw_response.txt','interface_audit.json','selection.json']:shutil.copy2(old/name,dest/name)
atomic_json(ROOT/'audit/UNIFORM_REUSE.json',dict(videos=91,all_pass=all(r['pass_'] for r in rows),source='common1fps regenerated baseline, not older uniform0.25fps',rows=rows),exclusive=False)
print('FULL UNIFORM REUSED',len(rows),flush=True)
