#!/usr/bin/env python3
"""Post-inference report and offline GT diagnostics; cannot modify selections."""
import pathlib,sys,json,csv,hashlib,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,atomic_json,MAP
METHODS=['uniform_common1fps','uniform75','uniform_pair75','tree75']
E=sorted((ROOT/'evaluations').glob('test_*/metrics.json'))[-1].parent
metrics=json.loads((E/'metrics.json').read_text());per=json.loads((E/'per_video.json').read_text());inst=json.loads((E/'instances.json').read_text())
m={r['method']:r for r in metrics};v={(r['method'],r['video_id']):r for r in per}
assert set(m)==set(METHODS) and all(r['completed']==r['expected']==91 for r in metrics)
sa=json.loads((ROOT/'audit/SELECTION_AUDIT.json').read_text());by={r['video_id']:r for r in sa}
rows=[];full=m['uniform_common1fps'];parts=['macro_f1','edit','F1@25','F1@50']
for method in METHODS:
 r=m[method];preds=[json.loads(p.read_text()) for p in (ROOT/'results').glob(f'{method}__test__*/attempt_*/prediction.json')];assert len(preds)==91
 aa=[p.parent/'interface_audit.json' for p in (ROOT/'results').glob(f'{method}__test__*/attempt_*/prediction.json')]
 own=[x for x in inst if x['method']==method];matched=[x for x in own if x['match_iou25']]
 boundary=[abs(x['pred_start']-x['start_sec']) for x in matched]+[abs(x['pred_end']-x['end_sec']) for x in matched]
 near=sum(any(abs(t-b)<=2 for t in x['selected_timestamps']) for x in own for b in [x['start_sec'],x['end_sec']])
 row={k:r[k] for k in ['method','completed','expected','mean_k','accuracy','macro_f1','edit','F1@10','F1@25','F1@50','primary_aggregate','matched_instances','gt_instances','repeated_gt_instances','repeated_matched_iou25','parse_errors','invalid_segments','mean_gen_sec','peak_gib']}
 row.update(frame_reduction=1-r['mean_k']/full['mean_k'],primary_delta_vs_full=r['primary_aggregate']-full['primary_aggregate'],near_retention_descriptive=bool(r['primary_aggregate']-full['primary_aggregate']>=-.02 and all(r[x]-full[x]>=-.03 for x in parts)),mean_input_tokens=float(np.mean([p['input_tokens'] for p in preds])),mean_visual_tokens=float(np.mean([json.loads(p.read_text())['video_token_count'] for p in aa])),mean_decode_sec=float(np.mean([p['decode_sec'] for p in preds])),mean_processor_sec=float(np.mean([p['processor_sec'] for p in preds])),mean_total_sec=float(np.mean([p['total_sec'] for p in preds])),mean_cached_selection_sec=float(np.mean([a['selection_sec'] for a in sa])) if method=='tree75' else 0.,instances_with_evidence=sum(x['selected_unique_frames']>0 for x in own),boundary_mae_matched_only_sec=float(np.mean(boundary)) if boundary else None,instance_endpoints_with_own_evidence_within2sec=near,instance_endpoint_count=2*len(own))
 rows.append(row)
atomic_json(ROOT/'reports/main.json',rows,exclusive=False)
with (ROOT/'reports/main.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
KEYS={'accuracy':'accuracy_known_timeline','macro_f1':'macro_f1_4','edit':'edit','F1@10':'F1@10','F1@25':'F1@25','F1@50':'F1@50'}
pairs=[];summaries=[]
for candidate,reference in [('tree75','uniform_common1fps'),('tree75','uniform75'),('tree75','uniform_pair75'),('uniform75','uniform_common1fps'),('uniform_pair75','uniform_common1fps')]:
 own=[]
 for vid in sorted(by):
  x,y=v[candidate,vid],v[reference,vid];z=dict(candidate=candidate,reference=reference,video_id=vid,actual_k=x['actual_k'],reference_k=y['actual_k'])
  for k,key in KEYS.items():z[k+'_delta']=x[key]-y[key]
  z['primary_delta']=float(np.mean([z[k+'_delta'] for k in parts]));own.append(z);pairs.append(z)
 s=dict(candidate=candidate,reference=reference,videos=len(own))
 for key in [k+'_delta' for k in KEYS]+['primary_delta']:
  ds=np.array([x[key] for x in own]);s[key]=dict(mean=float(ds.mean()),wins=int((ds>1e-12).sum()),losses=int((ds< -1e-12).sum()),ties=int((np.abs(ds)<=1e-12).sum()))
 summaries.append(s)
with (ROOT/'reports/paired.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=pairs[0].keys());w.writeheader();w.writerows(pairs)
atomic_json(ROOT/'reports/paired_summary.json',summaries,exclusive=False)
# Actual model-input audit: every new result must match the pre-frozen minimal selection.
input_checks=[]
for method in METHODS[1:]:
 for vid in sorted(by):
  p=next((ROOT/'results').glob(f'{method}__test__vid{vid}/attempt_*/prediction.json'));r=json.loads(p.read_text());a=json.loads((p.parent/'interface_audit.json').read_text());sp=ROOT/'selections'/f'{method}__test__vid{vid}.json';s=json.loads(sp.read_text());idx=s['frame_indices'];ts=s['timestamps_sec']
  checks=dict(prediction_frames_exact=r['sampling']['frame_indices']==idx,selection_hash_exact=r['selection_sha256']==hashlib.sha256(sp.read_bytes()).hexdigest(),count_unique=len(idx)==len(set(idx))==r['actual_k_used'],time_sorted=ts==sorted(ts),audit_pairs_exact=a['temporal_pairs']==[idx[i:i+2] for i in range(0,len(idx),2)],audit_timestamps_exact=a['original_frame_timestamps_sec']==ts,grid_exact=a['video_grid_thw']==[[len(idx)//2,12,16]],timestamps_tokens_exact=a['actual_timestamp_tokens_sec']==[round((ts[i]+ts[i+1])/2,1) for i in range(0,len(ts),2)],read_gt_false=r['read_gt'] is False,selection_minimal=set(s)<=set(['schema_version','video_id','split','method','k_budget','actual_k','frame_indices','timestamps_sec','oracle_diagnostic','selection_read_gt']))
  assert all(checks.values()),(method,vid,checks)
  input_checks.append(dict(method=method,video_id=vid,checks=checks))
atomic_json(ROOT/'audit/ACTUAL_INPUT_AUDIT.json',dict(all_pass=True,videos=91,jobs=273,rows=input_checks),exclusive=False)
freeze=json.loads((ROOT/'events/TEST_FREEZE.json').read_text())
for name,h in freeze['source_hashes'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
for name,h in freeze['selection_hashes'].items():assert hashlib.sha256((ROOT/'selections'/name).read_bytes()).hexdigest()==h,name
# Budget comparison figure.
fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
for ax,key,title in zip(axes,['primary_aggregate','macro_f1','edit'],['Primary aggregate','Macro-F1','Edit']):
 for reduced,label,color,marker in [('uniform75','Standard Uniform','#777777','o'),('uniform_pair75','Uniform pair thinning','#e39436','s'),('tree75','Uniform + Tree75','#2066a8','D')]:
  rr=next(x for x in rows if x['method']==reduced)
  ax.plot([rr['mean_k'],full['mean_k']],[100*rr[key],100*full[key]],marker=marker,color=color,label=label)
 ax.set_title(title);ax.set_xlabel('Mean actual frames / video');ax.set_ylabel('Score (%)');ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('Frozen Tree75 on test91: quality vs frame budget')
fig.savefig(ROOT/'reports/test91_budget.png',dpi=180);fig.savefig(ROOT/'reports/test91_budget.pdf');plt.close(fig)
# Best/worst paired cases, plus a near-zero case; honest numeric selection only.
def ps(x):return np.mean([x[k] for k in ['macro_f1_4','edit','F1@25','F1@50']])
ds={vid:ps(v['tree75',vid])-ps(v['uniform_common1fps',vid]) for vid in by}
cases=[max(ds,key=ds.get),min(ds,key=ds.get),min(ds,key=lambda i:abs(ds[i]))];cases=list(dict.fromkeys(cases));gt={}
for ann in csv.DictReader(open('@@CATAFRAME_ANNOTATIONS@@')):
 vid=int(ann['video_id'])
 if vid in cases:gt.setdefault(vid,[]).append((int(ann['start_frame'])/25,(int(ann['end_frame'])+1)/25,MAP.get(int(ann['phase_id']),0)))
colors=['#ddd','#4e79a7','#f28e2b','#59a14f','#e15759']
fig,axes=plt.subplots(len(cases),1,figsize=(14,3*len(cases)),layout='constrained');axes=np.atleast_1d(axes)
for ax,vid in zip(axes,cases):
 for y,method in enumerate(METHODS[::-1]):
  pp=next((ROOT/'results').glob(f'{method}__test__vid{vid}/attempt_*/prediction.json'));pred=json.loads(pp.read_text());dur=pred['sampling']['duration_sec']
  for seg in pred['segments']:ax.broken_barh([(seg['start_sec'],seg['end_sec']-seg['start_sec'])],(y-.28,.56),facecolors=colors[int(seg['phase_id'])],edgecolors='white')
  for t in pred['sampling']['frame_timestamps_sec']:ax.plot([t,t],[y-.38,y-.31],color='black',linewidth=.4)
 for start,end,c in gt[vid]:ax.broken_barh([(start,end-start)],(3.72,.56),facecolors=colors[c],edgecolors='white')
 ax.set_yticks(range(5),['Tree75','Uniform pair75','Uniform75','Full Uniform','GT mapped']);ax.set_ylim(-.5,4.5);ax.set_xlim(0,dur);ax.set_title(f'vid{vid} tree75 vs full: paired Primary {ds[vid]*100:+.2f} pp');ax.grid(axis='x',alpha=.15);ax.set_xlabel('True time (sec); ticks are selected frames; GT offline only')
fig.suptitle('Test91 best, worst and near-zero paired cases (numeric selection; no semantic label)');fig.savefig(ROOT/'reports/test91_timelines.png',dpi=170);fig.savefig(ROOT/'reports/test91_timelines.pdf');plt.close(fig)
atomic_json(ROOT/'reports/CASE_IDS.json',dict(case_video_ids=cases,per_video_paired_primary_delta=ds),exclusive=False)
# Markdown is rebuilt from complete artifacts, preserving scientific source.
lines=['# Frozen Uniform + Tree75: test91 results','',f'Raw evaluation: `{E}`. 273 new predictions + 91 exactly audited baseline reuses; no post-test tuning.','', '| Method | N | K | Fewer frames | Acc | Macro-F1 | Edit | F1@10 | F1@25 | F1@50 | Primary |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append('| '+r['method']+f" | {r['completed']} | {r['mean_k']:.2f} | {r['frame_reduction']*100:.1f}% | "+' | '.join(f'{r[x]*100:.2f}' for x in ['accuracy','macro_f1','edit','F1@10','F1@25','F1@50','primary_aggregate'])+' |')
lines+=['','Primary = mean(pooled Macro-F1, mean-video Edit, pooled F1@25, pooled F1@50). Paired per-video means below are a different estimand.','', '| Comparison | Paired Primary mean Δ pp | Wins | Losses | Ties |','|---|---:|---:|---:|---:|']
for s in summaries:
 t=s['primary_delta'];lines.append(f"| {s['candidate']} vs {s['reference']} | {100*t['mean']:+.3f} | {t['wins']} | {t['losses']} | {t['ties']} |")
lines+=['','| Method | IoU25 instances | Repeated matched | Instances with evidence | Matched-only boundary MAE s | Visual tokens | Generation s | Decode s | Processor s | Inference job total s |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"| {r['method']} | {r['matched_instances']}/{r['gt_instances']} | {r['repeated_matched_iou25']}/{r['repeated_gt_instances']} | {r['instances_with_evidence']}/{r['gt_instances']} | {r['boundary_mae_matched_only_sec']:.2f} | {r['mean_visual_tokens']:.1f} | {r['mean_gen_sec']:.2f} | {r['mean_decode_sec']:.2f} | {r['mean_processor_sec']:.3f} | {r['mean_total_sec']:.2f} |")
tr=next(r for r in rows if r['method']=='tree75');lines+=['',f"Tree75 descriptive retention tolerance passes: **{tr['near_retention_descriptive']}**. Primary delta vs full Uniform: **{100*tr['primary_delta_vs_full']:+.3f}pp**. Tolerances were fixed on val (Primary loss <=2pp; each Macro-F1/Edit/F1@25/F1@50 loss <=3pp). They are practical thresholds, not a statistical noninferiority proof.",'',f"Cached selection/tree build: {tr['mean_cached_selection_sec']:.3f}s/video. Full DINO extraction was not remeasured and is not charged to this cached timing. Full baseline inference timings were reused from another cohort. Reduced tokens alone do not prove end-to-end speedup.",'','Boundary MAE is computed ONLY on same-class one-to-one IoU25 matched GT instances and has survivor bias. Evidence coverage is offline GT time location, not semantic verification. Original phases6/9 are merged into rel4 class3. Time coverage is part of the intervention; tree intervals cover all leaves but selected medoids can leave gaps or miss instances.','', 'The 91-video split has previously been evaluated for older methods; this candidate was selected on val10 before its test run. No claim of a never-exposed test or clinical causality.','', 'Artifacts: reports/main.csv, reports/paired.csv, reports/paired_summary.json; evaluations/*/{metrics,per_video,instances}.json; trees/; selections/; results/*/attempt_*/{prediction.json,raw_response.txt,prompt.txt,interface_audit.json}; audit/ACTUAL_INPUT_AUDIT.json; events/TEST_FREEZE.json.','', 'Figures: reports/test91_budget.png/pdf; reports/test91_timelines.png/pdf. Evaluation command: `python -I evaluate.py --split test`; report command: `python -I report_test.py`.']
(ROOT/'reports/REPORT.md').write_text('\n'.join(lines)+'\n')
atomic_json(ROOT/'events/EVALUATION_COMPLETE.json',dict(time=time.time(),evaluation=str(E),new_predictions=273,reused=91,source_selection_actual_input_audit_pass=True,methods=METHODS,test_parameters_changed=False,failed_attempts=len(list((ROOT/'results').glob('*/attempt_*/error.json')))),exclusive=False)
atomic_json(ROOT/'TRACKER.json',dict(state='completed',test_videos=91,candidate='tree75',new_predictions=273,reused=91,source_frozen=True,source_hash_verified=True,test_parameters_changed=False,evaluation=str(E),report=str(ROOT/'reports/REPORT.md')),exclusive=False)
for row in rows:print(json.dumps(row),flush=True)
print('TEST_REPORT_COMPLETE',flush=True)
