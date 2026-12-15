#!/usr/bin/env python3
import pathlib,sys,json,csv,hashlib
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT
p=sorted((ROOT/'evaluations').glob('val_*/metrics.json'))[-1];e=p.parent
metrics=json.loads(p.read_text());per=json.loads((e/'per_video.json').read_text());inst=json.loads((e/'instances.json').read_text())
m={r['method']:r for r in metrics};v={(r['method'],r['video_id']):r for r in per}
assert set(m)=={'uniform_common1fps','tree75','tree50','uniform75','uniform50','uniform_pair75','uniform_pair50'} and all(r['completed']==10 for r in metrics)
audit=json.loads((ROOT/'audit/SELECTION_AUDIT.json').read_text())+json.loads((ROOT/'audit/PAIR_CONTROLS.json').read_text());ar={(r['method'],r['video_id']):r for r in audit}
rows=[]
for name in ['uniform_common1fps','uniform75','uniform_pair75','tree75','uniform50','uniform_pair50','tree50']:
 r=m[name];pred=[json.loads(q.read_text()) for q in (ROOT/'results').glob(f'{name}__val__vid*/attempt_*/prediction.json')]
 assert len(pred)==10
 original=m['uniform_common1fps'];ratio=r['mean_k']/original['mean_k']
 pres=r['primary_aggregate']-original['primary_aggregate']
 parts=['macro_f1','edit','F1@25','F1@50']
 retention=pres>=-.02 and all(r[x]-original[x]>=-.03 for x in parts)
 row={k:r[k] for k in ['method','completed','mean_k','accuracy','macro_f1','edit','F1@10','F1@25','F1@50','primary_aggregate','matched_instances','gt_instances','mean_gen_sec','peak_gib']}
 row.update(frame_reduction=1-ratio,primary_delta_vs_full=pres,near_retention_exploratory=bool(retention),mean_input_tokens=float(np.mean([x['input_tokens'] for x in pred])),mean_visual_tokens=float(np.mean([json.loads((q.parent/'interface_audit.json').read_text())['video_token_count'] for q in (ROOT/'results').glob(f'{name}__val__vid*/attempt_*/prediction.json')])),mean_decode_sec=float(np.mean([x['decode_sec'] for x in pred])),mean_processor_sec=float(np.mean([x['processor_sec'] for x in pred])),mean_total_sec=float(np.mean([x['total_sec'] for x in pred])),cache_selection_sec=float(np.mean([ar[(name,x['video_id'])]['select_sec'] for x in pred])) if name.startswith('tree') else 0.,instances_with_selected_frame=sum(x['selected_unique_frames']>0 for x in inst if x['method']==name))
 rows.append(row)
(ROOT/'reports/main.json').write_text(json.dumps(rows,indent=2)+'\n')
with (ROOT/'reports/main.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
keys={'accuracy':'accuracy_known_timeline','macro_f1':'macro_f1_4','edit':'edit','F1@10':'F1@10','F1@25':'F1@25','F1@50':'F1@50'}
pairs=[];summaries=[]
for a,b in [('tree75','uniform75'),('tree50','uniform50'),('tree75','uniform_pair75'),('tree50','uniform_pair50'),('tree75','uniform_common1fps'),('tree50','uniform_common1fps'),('uniform75','uniform_common1fps'),('uniform50','uniform_common1fps')]:
 rr=[]
 for vid in sorted(k[1] for k in v if k[0]==a):
  x,y=v[(a,vid)],v[(b,vid)];r=dict(candidate=a,reference=b,video_id=vid)
  for name,key in keys.items():r[name+'_delta']=x[key]-y[key]
  r['primary_delta']=float(np.mean([r[k+'_delta'] for k in ['macro_f1','edit','F1@25','F1@50']]))
  rr.append(r);pairs.append(r)
 summary=dict(candidate=a,reference=b,videos=10)
 for key in [x+'_delta' for x in keys]+['primary_delta']:
  ds=np.array([x[key] for x in rr]);summary[key]=dict(mean=float(ds.mean()),wins=int((ds>1e-12).sum()),losses=int((ds< -1e-12).sum()),ties=int((np.abs(ds)<=1e-12).sum()))
 summaries.append(summary)
with (ROOT/'reports/paired.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
(ROOT/'reports/paired_summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
lines=['# Uniform + adjacent pair-tree compression: val10','',f'Evaluation: {e}', '', 'Fixed budgets and method were frozen before this run. Existing 10 full Uniform predictions were reused; 60 new predictions evaluated (40 initial + 20 pair-preserving controls). Single validation set already used for method development; this is feasibility evidence only.', '', '| Method | K | Removed | Acc | Macro-F1 | Edit | F1@10 | F1@25 | F1@50 | Primary | Gen sec |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
 lines.append('| '+r['method']+' | '+f"{r['mean_k']:.2f} | {r['frame_reduction']*100:.1f}% | "+' | '.join(f'{r[x]*100:.2f}' for x in ['accuracy','macro_f1','edit','F1@10','F1@25','F1@50','primary_aggregate'])+f" | {r['mean_gen_sec']:.2f} |")
lines+=['','Primary = mean of pooled Macro-F1, mean-video Edit, pooled F1@25 and F1@50. Per-video means in paired_summary.json are separate estimates, not pooled table deltas.', '', 'Near-retention is a preregistered descriptive tolerance (primary loss <=2pp, each Macro-F1/Edit/F1@25/F1@50 loss <=3pp), NOT statistical noninferiority.']
for r in rows[1:]:lines.append(f"- {r['method']}: primary change {r['primary_delta_vs_full']*100:+.2f}pp; exploratory retention {r['near_retention_exploratory']}; GT instances selected {r['instances_with_selected_frame']}/{r['gt_instances']}; IoU25 matches {r['matched_instances']}/{r['gt_instances']}.")
lines+=['','Tree leaves are exact original Uniform temporal pairs. Tree intervals cover all leaves, but representative pairs do not necessarily cover all GT instances. Long timestamp gaps and endpoint losses are in audit/SELECTION_AUDIT.json. The first/second frame pairing remains intact for retained leaves. Reduced standard Uniform controls use the full common pool and may form different pairs.','', 'Correct patch pooling retains all 384 feature channels; see audit/HISTORICAL_PATCH_CORRECTION.md. No claim of semantic operation identity or causality. No test data evaluated.','', 'Costs: cached selection cost is included in main.csv, but cold full DINO extraction was not remeasured. Full and reduced inference ran at different wall times; decode and generation savings must not be inferred solely from frame/token ratio.','', 'Raw responses: results/; trees and every merge: trees/; minimal worker inputs: selections/; freeze: events/VAL_FREEZE.json; all six paired endpoints: reports/paired.csv.']
(ROOT/'reports/REPORT.md').write_text('\n'.join(lines)+'\n')
frozen=json.loads((ROOT/'events/VAL_FREEZE.json').read_text());fail={}
for f,h in frozen['source_hashes'].items():
 if hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=h:fail[f]='source mismatch'
for f,h in frozen['selection_hashes'].items():
 if hashlib.sha256((ROOT/'selections'/f).read_bytes()).hexdigest()!=h:fail[f]='selection mismatch'

control=json.loads((ROOT/'events/PAIR_CONTROL_FREEZE.json').read_text())
for f,h in control['selection_hashes'].items():
 if hashlib.sha256((ROOT/'selections'/f).read_bytes()).hexdigest()!=h:fail[f]='pair control selection mismatch'
assert not fail,fail
(ROOT/'events/COMPLETED.json').write_text(json.dumps(dict(new_predictions=60,reused_predictions=10,failed_attempts=len(list((ROOT/'results').glob('*/attempt_*/error.json'))),source_and_selection_hashes_verified=True,evaluation=str(e),test_run=False),indent=2)+'\n')
for row in rows:print(json.dumps(row),flush=True)
