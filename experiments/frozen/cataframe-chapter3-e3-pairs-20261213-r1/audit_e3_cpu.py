#!/usr/bin/env python3
"""CPU sequence/coverage/leak audit for E3. GT stays in this audit process."""
from __future__ import annotations
import ast,csv,hashlib,json,math,pathlib,re,sys
import numpy as np
from collections import Counter
HERE=pathlib.Path(__file__).resolve().parent

def load_functions(path,constants=()):
    ns={'np':np,'re':re,'json':json,'math':math}
    tree=ast.parse(pathlib.Path(path).read_text());nodes=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef):nodes.append(node)
        elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in node.targets):nodes.append(node)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return ns
REPO=HERE.parent
PRIOR=REPO/'cataframe-prism-ours-20261213-r1'
SEL=HERE/'selections';REP=HERE/'reports';REP.mkdir(exist_ok=True)
build=json.loads((HERE/'audit/BASE_BUILD_RECORD.json').read_text())
videos={v['video_id']:v for v in json.loads((HERE/'manifests/val10_manifest.json').read_text())['videos']}
gt=json.loads((HERE/'audit/gt_target_instances.json').read_text())
records={v['video_id']:v for v in build['records']}
seq_rows=[];coverage=[];errors=[];reuse=[]
for vid,rec in sorted(records.items()):
    docs={}
    for m in ('uniform_e3','same_instance_visual','same_instance_random'):
        p=SEL/f'e3__{m}__k{rec["k"]}__vid{vid}.json';docs[m]=json.loads(p.read_text())
    arms={m:{'pos':d['selected_pool_positions'],'idx':d['selected_source_frame_indices'],'ts':d['timestamps_sec']} for m,d in docs.items()}
    for m,a in arms.items():
        if not (len(a['pos'])==rec['k']==len(a['idx'])==len(a['ts']) and len(set(a['idx']))==rec['k'] and a['pos']==sorted(a['pos'])):
            errors.append(f'invalid arm {vid} {m}')
    changed=set(r['pair_rank'] for r in rec['replacements'])
    for pr in range(rec['k']//2):
        base=(arms['uniform_e3']['pos'][2*pr:2*pr+2],arms['uniform_e3']['idx'][2*pr:2*pr+2],arms['uniform_e3']['ts'][2*pr:2*pr+2])
        vis=(arms['same_instance_visual']['pos'][2*pr:2*pr+2],arms['same_instance_visual']['idx'][2*pr:2*pr+2],arms['same_instance_visual']['ts'][2*pr:2*pr+2])
        ran=(arms['same_instance_random']['pos'][2*pr:2*pr+2],arms['same_instance_random']['idx'][2*pr:2*pr+2],arms['same_instance_random']['ts'][2*pr:2*pr+2])
        untouched=(pr not in changed)
        exact_base_visual=(vis==base);exact_base_random=(ran==base)
        if untouched and (not exact_base_visual or not exact_base_random):errors.append(f'unreplaced pair drift {vid} {pr}')
        visual_ts=sum(vis[2])/2;random_ts=sum(ran[2])/2;source_ts=sum(base[2])/2
        seq_rows.append({
            'video_id':vid,'pair_rank':pr,'replaced':not untouched,
            'base_pool_positions':base[0],'base_source_indices':base[1],'base_timestamps_sec':base[2],'base_pair_timestamp_sec':source_ts,
            'visual_pool_positions':vis[0],'visual_source_indices':vis[1],'visual_timestamps_sec':vis[2],'visual_pair_timestamp_sec':visual_ts,
            'random_pool_positions':ran[0],'random_source_indices':ran[1],'random_timestamps_sec':ran[2],'random_pair_timestamp_sec':random_ts,
            'unreplaced_exact_same':untouched and exact_base_visual and exact_base_random,
            'visual_span_sec':vis[2][1]-vis[2][0],'random_span_sec':ran[2][1]-ran[2][0],
            'base_span_sec':base[2][1]-base[2][0],
            'visual_minus_random_pair_timestamp_sec':visual_ts-random_ts,
            'visual_minus_random_span_sec':(vis[2][1]-vis[2][0])-(ran[2][1]-ran[2][0]),
        })
    # Full GT-stage coverage counts must be unchanged even though frame identities move.
    for t in gt[str(vid)]:
        counts={}
        for m,a in arms.items():
            counts[m]=sum(t['start_sec']<=x<t['end_sec'] for x in a['ts'])
        if len(set(counts.values()))!=1:errors.append(f'instance coverage changed {vid} inst={t["target_instance"]} {counts}')
        coverage.append({'video_id':vid,'target_instance':t['target_instance'],'class_id':t['class_id'],**{f'{m}_selected':v for m,v in counts.items()},'coverage_equal':len(set(counts.values()))==1})
    # Reuse gate against the exact prior Uniform prediction.
    pred_path=PRIOR/f'results/PRISM_OURS__uniform_pool__k{rec["k"]}__vid{vid}/attempt_01/prediction.json'
    pred=json.loads(pred_path.read_text())
    prior_sel=json.loads((PRIOR/f'selections/uniform_pool__k{rec["k"]}__vid{vid}.json').read_text())
    exact=prior_sel['selected_source_frame_indices']==arms['uniform_e3']['idx'] and prior_sel['timestamps_sec']==arms['uniform_e3']['ts']
    rwv=load_functions(HERE/'vendor/run_whole_video_v2.py',('PHASE_DEFINITIONS','PROMPT_VERSION'))
    current_prompt=rwv['build_prompt'](videos[vid]['duration_sec'])
    prompt_ok=pred['prompt_version']=='whole_video_rel4_v2_20261212' and pred['full_prompt']==current_prompt
    model_ok=pred['model']=='@@CATAFRAME_MODEL_PATH@@' and pred.get('dtype')=='bfloat16' and pred.get('quantization') is None
    interface=json.loads((pred_path.parent/'interface_audit.json').read_text())
    input_ok=interface['passed'] and interface['processor_resolution']==[256,192] and interface['video_grid_thw']==[[rec['k']//2,12,16]] and interface['frame_count']==rec['k']
    worker_ok=(HERE/'worker.py').read_bytes()==(PRIOR/'worker.py').read_bytes()
    common_ok=(HERE/'common.py').read_bytes()==(PRIOR/'common.py').read_bytes()
    prior_vendor=json.loads((HERE/'audit/REUSABLE_PRIOR_VENDOR_SHA256.json').read_text())
    vendor_ok=all(hashlib.sha256(f.read_bytes()).hexdigest()==prior_vendor.get(f.name) for f in (HERE/'vendor').glob('*') if f.is_file()) and set(prior_vendor)=={f.name for f in (HERE/'vendor').glob('*') if f.is_file()}
    manifest_ok=(HERE/'manifests/model_files_sha256_verified.json').read_bytes()==(PRIOR/'manifests/model_files_sha256_verified.json').read_bytes()
    approved=exact and prompt_ok and model_ok and input_ok and worker_ok and common_ok and vendor_ok and manifest_ok
    reuse.append({'video_id':vid,'k':rec['k'],'baseline_prediction':str(pred_path),'selection_indices_timestamps_exact':exact,'prompt_version_and_full_prompt_exact':prompt_ok,'model_dtype_quant_ok':model_ok,'processor_interface_ok':input_ok,'worker_sha256_match':worker_ok,'common_sha256_match':common_ok,'vendor_files_match':vendor_ok,'model_hash_manifest_match':manifest_ok,'reuse_approved':approved,'input_tokens':pred['input_tokens'],'decode_args_expected':'greedy; max_new_tokens=4096 from identical worker/common code'})

forbidden={'target_instance','class_id','original_phase','start_frame','end_frame','target_start_sec','target_end_sec','repeated_original_phase'}
def keys_walk(x):
    if isinstance(x,dict):
        for k,v in x.items():yield k;yield from keys_walk(v)
    elif isinstance(x,list):
        for v in x:yield from keys_walk(v)
leaks=[]
for p in sorted(SEL.glob('*.json')):
    bad=sorted(set(keys_walk(json.loads(p.read_text())))&forbidden)
    if bad:leaks.append({'file':p.name,'forbidden_keys':bad})
job_leaks=[]
for p in sorted((HERE/'jobs').glob('*.json')):
    bad=sorted(set(keys_walk(json.loads(p.read_text())))&forbidden)
    if bad:job_leaks.append({'file':p.name,'forbidden_keys':bad})
    if set(json.loads(p.read_text()))-{'phase','job_id','video_id','method','selection_path'}:job_leaks.append({'file':p.name,'extra_keys':sorted(set(json.loads(p.read_text())))})

with (REP/'E3_pair_sequence_audit.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(seq_rows[0]));w.writeheader()
    for r in seq_rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})
with (REP/'E3_instance_coverage_audit.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(coverage[0]));w.writeheader();w.writerows(coverage)
(HERE/'audit/BASELINE_REUSE_AUDIT.json').write_text(json.dumps(reuse,indent=2)+'\n')
status={
 'status':'passed' if not errors and not leaks and not job_leaks and all(r['reuse_approved'] for r in reuse) else 'failed',
 'errors':errors,'selection_label_leaks':leaks,'job_label_or_extra_leaks':job_leaks,
 'selection_files':len(list(SEL.glob('*.json'))),'model_jobs':len(list((HERE/'jobs').glob('*.json'))),'reused_baseline_jobs':sum(r['reuse_approved'] for r in reuse),
 'pair_rows':len(seq_rows),'unreplaced_pairs_exact':sum(r['unreplaced_exact_same'] for r in seq_rows),'replaced_pairs':sum(r['replaced'] for r in seq_rows),
 'instance_rows':len(coverage),'instance_coverage_equal':sum(r['coverage_equal'] for r in coverage),
 'gt_boundary':'only this CPU audit and build audit read GT; worker receives minimized selection files without instance/class/original-phase keys',
}
(HERE/'audit/SEQUENCE_AND_REUSE_GATE.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status,indent=2))
sys.exit(0 if status['status']=='passed' else 1)
