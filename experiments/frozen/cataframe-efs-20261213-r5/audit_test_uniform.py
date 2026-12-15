#!/usr/bin/env python3
"""CPU-only audit of historical test91 Uniform against the frozen common-pool rule."""
import hashlib,json,pathlib,sys
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,target_k,legacy_modules,atomic_json
HROOT=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-rel4-32b-20261212')
D=manifest('test')[0];VIDEOS=[v for v in D['videos'] if v.get('split')=='test']
rwv,_,_=legacy_modules()
rows=[];fail=[]
for v in VIDEOS:
 vid=int(v['video_id']);fd=ROOT/'feature_cache'/f'test_vid_{vid}';meta=json.loads((fd/'meta.json').read_text())
 k=target_k(float(v['duration_sec']));n=int(meta['actual_num_frames'])
 pos=sorted(set(int(round(x)) for x in np.linspace(0,n-1,num=min(k,n))))
 cur_idx=[int(meta['frame_indices'][i]) for i in pos]
 cur_ts=[i/float(meta['native_fps']) for i in cur_idx]
 hp=HROOT/'results/test/uniform0.25fps'/f'video_{vid}'/'attempt_01'
 pred=json.loads((hp/'prediction.json').read_text());sel=json.loads((hp/'selection.json').read_text());audit=json.loads((hp/'interface_audit.json').read_text())
 hist_idx=list(pred['sampling']['frame_indices']);hist_ts=list(pred['sampling']['frame_timestamps_sec']);hist_sel=list(sel['actual_used_indices'])
 prompt=(hp/'prompt.txt').read_text();expected_prompt=rwv['build_prompt'](float(v['duration_sec']))
 phase_texts=[x[2] for x in rwv['PHASE_DEFINITIONS']]
 checks={
  'manifest_duration_exact':float(meta['duration_sec'])==float(v['duration_sec']),
  'native_fps_exact':float(meta['native_fps'])==float(v['fps']),
  'native_frames_exact':int(meta['native_total_frames'])==int(v['n_frames']),
  'k_exact':len(cur_idx)==int(pred['actual_k_used'])==int(pred.get('target_k',len(cur_idx))),
  'positions_exact':cur_idx==hist_idx==hist_sel,
  'timestamps_exact':len(cur_ts)==len(hist_ts) and all(abs(a-b)<1e-12 for a,b in zip(cur_ts,hist_ts)),
  'prompt_exact':prompt==expected_prompt==pred['full_prompt'],
  'prompt_version_exact':pred['prompt_version']==rwv['PROMPT_VERSION']=='whole_video_rel4_v2_20261212',
  'query_options_exact':sel.get('query_options')==phase_texts,
  'processor_resolution_exact':audit.get('processor_resolution')==[256,192] and pred['sampling'].get('resized_resolution')==[256,192],
  'model_path_exact':pred.get('model_path')=='@@CATAFRAME_MODEL_PATH@@',
  'model_manifest_exact':pred.get('model_hash_manifest')==str(HROOT/'model_files_sha256.json'),
  'no_gt_flag_exact':pred.get('prompt_only_no_gt') is True,
  'preexposed_flag_exact':pred.get('previous_test20_exposed') is False,
 }
 row=dict(video_id=vid,k=k,**checks,historical_prediction=str(hp/'prediction.json'),historical_selection=str(hp/'selection.json'),mismatch_count=sum(not x for x in checks.values()))
 rows.append(row)
 if row['mismatch_count']:fail.append(row)
runhash=hashlib.sha256((ROOT/'vendor/run_whole_video_v2.py').read_bytes()).hexdigest()
obj=dict(split='test',videos=len(VIDEOS),all_checks_pass=not fail,checks_passed=sum(not r['mismatch_count'] for r in rows),failures=fail,historical_code_hashes=json.loads((HROOT/'results/test/uniform0.25fps/video_269/attempt_01/prediction.json').read_text())['code_hashes'],current_prompt_source_sha256=runhash,prompt_source_hash_matches_history=(runhash=='82a2dc85dbc993a171b63588a219319ceca0520557a2a4495c4fe84472c1a430'),decoding_signature=dict(model='Qwen3-VL-32B-Instruct',dtype='bfloat16',device_map='cuda:0',attn_implementation='sdpa',max_new_tokens=4096,do_sample=False,temperature=None,top_p=None,top_k=None,return_dict_in_generate=True),provenance_note='Historical worker source and prediction manifest establish the frozen 32B/greedy protocol; dtype is BF16 in the historical worker source loaded from the same model path.',rows=rows)
out=ROOT/'audit'/'TEST_UNIFORM_REUSE_AUDIT.json';atomic_json(out,obj,exclusive=False)
print(json.dumps({k:v for k,v in obj.items() if k!='rows'},indent=2));print('OUT',out)
