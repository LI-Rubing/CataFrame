#!/usr/bin/env python3
import pathlib,sys,json,csv,hashlib,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,atomic_json
methods=['uniform_common1fps','tree_dense2','tree_dense4']
e=sorted((ROOT/'evaluations').glob('val_*/metrics.json'))[-1].parent
metrics=json.loads((e/'metrics.json').read_text());per=json.loads((e/'per_video.json').read_text());instances=json.loads((e/'instances.json').read_text())
assert len(metrics)==3 and all(x['completed']==x['expected']==10 for x in metrics)
sa=json.loads((ROOT/'audit/SELECTION_AUDIT.json').read_text());freeze=json.loads((ROOT/'events/VAL_FREEZE.json').read_text())
for f,h in freeze['source_hashes'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f
for f,h in freeze['selection_hashes'].items():assert hashlib.sha256((ROOT/'selections'/f).read_bytes()).hexdigest()==h,f
checks=[]
for sp in sorted((ROOT/'selections').glob('*.json')):
 s=json.loads(sp.read_text());idx=s['frame_indices'];ts=s['timestamps_sec'];p=next((ROOT/'results').glob(f"{s['method']}__val__vid{s['video_id']}/attempt_*/prediction.json"));r=json.loads(p.read_text());a=json.loads((p.parent/'interface_audit.json').read_text())
 c=dict(exact_frames=r['sampling']['frame_indices']==idx,exact_real_time=a['original_frame_timestamps_sec']==ts,
        exact_pairs=a['temporal_pairs']==[idx[i:i+2] for i in range(0,len(idx),2)],exact_grid=a['video_grid_thw']==[[len(idx)//2,12,16]],
        no_gt=r['read_gt'] is False,minimal=set(s)<=set(['schema_version','method','split','video_id','k_budget','actual_k','frame_indices','timestamps_sec','oracle_diagnostic','selection_read_gt']),
        selection_hash=r['selection_sha256']==hashlib.sha256(sp.read_bytes()).hexdigest(),unique_sorted=len(idx)==len(set(idx))==s['k_budget'] and idx==sorted(idx))
 assert all(c.values()),(sp,c)
 checks.append(dict(method=s['method'],video_id=s['video_id'],checks=c))
atomic_json(ROOT/'audit/ACTUAL_INPUT_AUDIT.json',dict(all_pass=True,jobs=20,rows=checks),exclusive=False)
rows=[];by={(r['method'],r['video_id']):r for r in per}
for method in methods:
 r=dict(next(x for x in metrics if x['method']==method));preds=[json.loads(p.read_text()) for p in (ROOT/'results').glob(f'{method}__val__*/attempt_*/prediction.json')]
 r['mean_input_tokens']=float(np.mean([p['input_tokens'] for p in preds]));r['mean_total_sec']=float(np.mean([p['total_sec'] for p in preds]));r['mean_selection_sec']=float(np.mean([a['selection_sec'] for a in sa if a['method']==method])) if method!='uniform_common1fps' else 0.
 r['mean_dense_candidates']=float(np.mean([a['dense_count'] for a in sa if a['method']==method])) if method!='uniform_common1fps' else None
 own=[x for x in instances if x['method']==method];r['instances_with_evidence']=sum(x['selected_unique_frames']>0 for x in own)
 rows.append(r)
atomic_json(ROOT/'reports/main.json',rows,exclusive=False)
fields=['method','completed','mean_dense_candidates','mean_k','accuracy','macro_f1','edit','F1@10','F1@25','F1@50','primary_aggregate','mean_input_tokens','mean_gen_sec','mean_total_sec','mean_selection_sec']
with (ROOT/'reports/main.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
pairs=[];summ=[]
keys={'accuracy':'accuracy_known_timeline','macro_f1':'macro_f1_4','edit':'edit','F1@10':'F1@10','F1@25':'F1@25','F1@50':'F1@50'}
for method in methods[1:]:
 own=[]
 for vid in sorted({r['video_id'] for r in per}):
  a,b=by[method,vid],by['uniform_common1fps',vid];assert a['actual_k']==b['actual_k']
  p=dict(method=method,video_id=vid,actual_k=a['actual_k'])
  for k,key in keys.items():p[k+'_delta']=a[key]-b[key]
  p['primary_delta']=float(np.mean([p[k+'_delta'] for k in ['macro_f1','edit','F1@25','F1@50']]))
  pairs.append(p);own.append(p)
 vals=np.asarray([p['primary_delta'] for p in own]);summ.append(dict(method=method,videos=10,paired_primary_mean=float(vals.mean()),wins=int((vals>1e-12).sum()),losses=int((vals< -1e-12).sum()),ties=int((abs(vals)<=1e-12).sum())))
with (ROOT/'reports/paired.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=pairs[0]);w.writeheader();w.writerows(pairs)
atomic_json(ROOT/'reports/paired_summary.json',summ,exclusive=False)
fig,ax=plt.subplots(figsize=(11,4.8),layout='constrained');metric_names=['accuracy','macro_f1','edit','F1@10','F1@25','F1@50','primary_aggregate'];x=np.arange(len(metric_names))
for i,r in enumerate(rows):ax.bar(x+(i-1)*.25,[100*r[k] for k in metric_names],width=.25,label=r['method'])
ax.set_xticks(x,['Acc','Macro-F1','Edit','F1@10','F1@25','F1@50','Primary']);ax.set_ylabel('Score (%)');ax.set_title('val10: dense selection, EXACT same per-video K (mean121.8)');ax.legend();ax.grid(axis='y',alpha=.2);fig.savefig(ROOT/'reports/val_equal_budget.png',dpi=180);plt.close(fig)
lines=['# Dense Uniform → Tree, same-budget val10','',f'Raw evaluation: `{e}`. All20 new jobs complete, plus10 exact audited Uniform reuses.','', '| Method | N | Dense candidates mean | Actual K mean | Acc | Macro-F1 | Edit | F1@10 | F1@25 | F1@50 | Primary |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
 nc=f"{r['mean_dense_candidates']:.1f}" if r['mean_dense_candidates'] else 'common pool'
 lines.append(f"| {r['method']} | 10 | {nc} | {r['mean_k']:.1f} | "+' | '.join(f'{100*r[k]:.2f}' for k in metric_names)+' |')
lines+=['','Primary = mean(pooled Macro-F1, mean-video Edit, pooled F1@25, pooled F1@50); per-video paired deltas are distinct.','']
for s in summ:lines.append(f"{s['method']}: paired Primary mean {100*s['paired_primary_mean']:+.3f}pp, {s['wins']} wins/{s['losses']} losses/{s['ties']} ties.")
lines+=['','All methods use identical per-video K, same underlying1fps common pool, DINO features, Qwen32B BF16, prompt,256x192 processor and greedy decoding. Dense2 uses a uniform common-pool subset. Candidate-pair spans and time coverage differ by design. No GT/downstream selection; no surgical semantic or pure visual causality claim.','', 'This is a new val10 experiment after failed Tree75 test91. No new test predictions in this phase. Cached selection cost excludes cold DINO extraction. Preserve both density arms; do not claim generalization from val10 alone.','', 'Artifacts: main.csv/json, paired.csv, paired_summary.json; ../audit/SELECTION_AUDIT.json, ACTUAL_INPUT_AUDIT.json; ../events/VAL_FREEZE.json; ../trees/, ../selections/, ../results/ raw responses; ../evaluations/ raw metrics and per-video/instance results.','', 'Commands: python -I select_dense.py; formal shepherd run -- python -I coordinator.py; python -I evaluate.py --split val; python -I report_dense.py.']
(ROOT/'reports/REPORT.md').write_text('\n'.join(lines)+'\n')
atomic_json(ROOT/'events/EVALUATION_COMPLETE.json',dict(time=time.time(),new=20,reused=10,input_audit_pass=True,test_started=False),exclusive=False)
atomic_json(ROOT/'TRACKER.json',dict(state='completed',new=20,reused=10,split='val',test_started=False,report=str(ROOT/'reports/REPORT.md')),exclusive=False)
for r in rows:print(json.dumps({k:r[k] for k in fields}),flush=True)
