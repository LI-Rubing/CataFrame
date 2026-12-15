#!/usr/bin/env python3
import hashlib,json,pathlib,shutil,sys
ROOT=pathlib.Path(__file__).resolve().parent
SRC=ROOT.parent/'cataframe-prism-ours-20261213-r1'
manifest=json.loads((ROOT/'manifests/val10_manifest.json').read_text());rows=[]
for v in manifest['videos']:
 vid=int(v['video_id']);matches=list((SRC/'selections').glob(f'uniform_pool__k*__vid{vid}.json'));assert len(matches)==1,(vid,matches)
 sel=json.loads(matches[0].read_text());k=int(sel['k'])
 resdirs=list((SRC/'results').glob(f'PRISM_OURS__uniform_pool__k{k}__vid{vid}'));assert len(resdirs)==1,(vid,resdirs)
 src=resdirs[0]/'attempt_01';pred=json.loads((src/'prediction.json').read_text())
 assert pred['actual_k_used']==k and pred['prompt_version']=='whole_video_rel4_v2_20261212' and pred['dtype']=='bfloat16' and pred['do_resize'] is False
 assert pred['sampling']['frame_indices']==sel['selected_source_frame_indices']
 pred['job_id']=f'uniform_common1fps__val__vid{vid}';pred['method']='uniform_common1fps';pred['reuse_source_job_id']=f'PRISM_OURS__uniform_pool__k{k}__vid{vid}';pred['reuse_protocol_verified']=True
 outsel=ROOT/'selections'/f'uniform_common1fps__val__vid{vid}.json';d=dict(sel);d['method']='uniform_common1fps';d['frame_indices']=d['selected_source_frame_indices'];d['selection_details']={'reused_exact_pool_uniform':str(matches[0])}
 outsel.write_text(json.dumps(d,indent=2)+'\n')
 od=ROOT/'results'/pred['job_id']/'attempt_01';od.mkdir(parents=True,exist_ok=False)
 (od/'prediction.json').write_text(json.dumps(pred,indent=2)+'\n')
 for name in ('raw_response.txt','prompt.txt','interface_audit.json'):
  if (src/name).exists():shutil.copy2(src/name,od/name)
 rows.append(dict(video_id=vid,k=k,selection_sha256=hashlib.sha256(outsel.read_bytes()).hexdigest(),source_selection=str(matches[0]),source_prediction=str(src/'prediction.json'),protocol_verified=True,reason='identical 1fps common-pool positions, 32B BF16, v2 prompt, 256x192 processor, greedy decoding'))
(ROOT/'audit/VAL_UNIFORM_REUSE.json').write_text(json.dumps({'count':len(rows),'rows':rows},indent=2)+'\n')
print(json.dumps({'reused':len(rows),'videos':[r['video_id'] for r in rows]}))
