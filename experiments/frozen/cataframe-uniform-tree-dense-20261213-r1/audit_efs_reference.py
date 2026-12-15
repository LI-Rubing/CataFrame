#!/usr/bin/env python3
"""Read-only historical EFS reference comparison; never changes new selections."""
import pathlib,sys,json,hashlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,target_k,legacy_modules,MODEL,atomic_json
old=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1');checks=[]
for v in manifest('val')[0]['videos']:
 vid=v['video_id'];p=old/'results'/f'efs_paper__val__vid{vid}'/'attempt_01';r=json.loads((p/'prediction.json').read_text());a=json.loads((p/'interface_audit.json').read_text());meta=json.loads((old/'feature_cache'/f'val_vid_{vid}'/'meta.json').read_text());idx=r['sampling']['frame_indices'];ts=[i/v['fps'] for i in idx];k=target_k(v['duration_sec'])
 c=dict(same_per_video_k=r['actual_k_used']==len(idx)==len(set(idx))==k,candidate_membership=set(idx)<=set(meta['frame_indices']),sorted=idx==sorted(idx),real_timestamps=a['original_frame_timestamps_sec']==ts,
  same_grid=a['video_grid_thw']==[[k//2,12,16]],same_resolution=a['processor_resolution']==[256,192] and r['do_resize'] is False,
  same_model=r['model']==MODEL,same_dtype=r['dtype']=='bfloat16',same_prompt=r['full_prompt']==legacy_modules()[0]['build_prompt'](v['duration_sec'])==(p/'prompt.txt').read_text(),same_video=r['video_sha256']==v['sha256'],no_gt=r['read_gt'] is False)
 assert all(c.values()),(vid,c)
 checks.append(dict(video_id=vid,checks=c,prediction=str(p/'prediction.json')))
source=old/'evaluations/val_20261213T125120Z/metrics.json';metric=next(x for x in json.loads(source.read_text()) if x['method']=='efs_paper');assert metric['completed']==10
atomic_json(ROOT/'reports/efs_reference.json',dict(all_input_checks_pass=True,metric=metric,metric_source=str(source),rows=checks,
 caveat='Historical paper reimplementation, not official EFS code; BLIP2 relevance additionally used. Same1fps pool and actual per-video K. Not counted as a new dense-tree job. Source decoding implementation recorded separately.'),exclusive=False)
for method,d in [('historical_efs',old),('dense_tree',ROOT)]:
 src=(d/'inference_worker.py').read_text();print(method,'worker_sha',hashlib.sha256(src.encode()).hexdigest(),'greedy4096_literal', 'max_new_tokens=4096,do_sample=False' in src)
print('EFS_REFERENCE_AUDIT_PASS',10,json.dumps({k:metric[k] for k in ['mean_k','accuracy','macro_f1','edit','F1@10','F1@25','F1@50','primary_aggregate']}))
