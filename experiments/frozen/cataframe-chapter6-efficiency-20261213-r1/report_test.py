#!/usr/bin/env python3
"""Chapter 6 aggregate report, paired deltas, bootstrap intervals, and curves."""
import json, pathlib, sys, re, csv, math
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT, atomic_json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
EVAL=max((ROOT/'evaluations').glob('test_*'), key=lambda p:p.stat().st_mtime)
metrics=json.loads((EVAL/'metrics.json').read_text()); per=json.loads((EVAL/'per_video.json').read_text())
for x in per:
 x['accuracy']=x['accuracy_known_timeline']; x['macro_f1']=x['macro_f1_4']
pred={p.parent.parent.name:json.loads(p.read_text()) for p in (ROOT/'results').glob('*/attempt_*/prediction.json')}
selaudit=json.loads((ROOT/'audit/SELECTION_AUDIT.json').read_text())

def meta(m):
    rate={'b0p25':.25,'b0p125':.125,'b0p0625':.0625,'b0p03125':.03125}
    label=next(x for x in rate if f'_{x}' in m)
    fam='Uniform' if m.startswith('uniform_') else 'Ours' if m.startswith('ours_') else 'Tree no-floor' if m.startswith('tree_nofloor_') else 'Ours+lambda.25'
    return fam,rate[label]

def mean(xs):
    xs=[x for x in xs if x is not None and math.isfinite(x)]
    return float(np.mean(xs)) if xs else None
def boot(d,n=10000,seed=20261213):
    d=np.asarray(d,float); rng=np.random.default_rng(seed)
    if len(d)==0:return None
    idx=rng.integers(0,len(d),(n,len(d)))
    vals=d[idx].mean(1)
    return dict(n=len(d),samples=n,mean=float(d.mean()),ci95=[float(np.quantile(vals,.025)),float(np.quantile(vals,.975))])
# Prediction costs by method.
cost={}
for jid,r in pred.items():
    m=r['method']; cost.setdefault(m,[]).append(r)
rows=[]; bym={}
for m in metrics:
    fam,rate=meta(m['method']); ps=cost[m['method']]; s=[x for x in selaudit if x.get('video_id') and (x.get('rate_fps')==rate) and ((m['method'].startswith('uniform_') and x.get('uniform_k')==x.get('actual_k')) or (m['method'].startswith('ours_') and not m['method'].startswith('ours_visual_') and x.get('ours_k')==x.get('actual_k')) or (m['method'].startswith('tree_nofloor_') and x.get('tree_nofloor_k')==x.get('actual_k')))]
    # Exact selection-time mapping is coarser for the historical visual arm; use its original run audit separately.
    if m['method'].startswith('ours_visual_'): sec=0.292
    else: sec=mean([x['selection_sec'] for x in s if 'selection_sec' in x]) or 0.0
    row=dict(method=m['method'],family=fam,rate_fps=rate,completed=m['completed'],expected=m['expected'],
             missing=len(m['missing_video_ids']),mean_k=m['mean_k'],accuracy=m['accuracy'],macro_f1=m['macro_f1'],
             edit=m['edit'],**{'F1@10':m['F1@10'],'F1@25':m['F1@25'],'F1@50':m['F1@50']},
             mean_gen_sec=mean([x.get('gen_sec') for x in ps]),mean_decode_sec=mean([x.get('decode_sec') for x in ps]),
             mean_processor_sec=mean([x.get('processor_sec') for x in ps]),mean_total_sec=mean([x.get('total_sec') for x in ps]),
             mean_input_tokens=mean([x.get('input_tokens') for x in ps]),peak_gib=max((x.get('peak_allocated_gib') or 0) for x in ps),
             mean_cached_selection_sec=sec,parse_errors=m['parse_errors'],invalid_segments=m['invalid_segments'])
    rows.append(row); bym[m['method']]=row
# Per-video CSV.
perout=ROOT/'reports/per_video.csv'; fields=sorted(set().union(*(x.keys() for x in per)))
with perout.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(per)
# Paired Uniform/Ours by budget.
pair=[]; pair_summary=[]
for rate in [.25,.125,.0625,.03125]:
    label=('b'+str(rate).replace('0.','0p')); a=f'ours_{label}'; b=f'uniform_{label}'
    if a not in bym or b not in bym:continue
    ar={int(x['video_id']):x for x in per if x['method']==a}; br={int(x['video_id']):x for x in per if x['method']==b}
    for vid in sorted(set(ar)&set(br)):
        z=dict(rate_fps=rate,video_id=vid,method=a,comparison='ours_minus_uniform')
        for k in ['accuracy','macro_f1_4','edit','F1@10','F1@25','F1@50','actual_k']:
            z[k+'_delta']=float(ar[vid][k]-br[vid][k])
        pair.append(z)
    sm=dict(rate_fps=rate,videos=len(pair and [z for z in pair if z['rate_fps']==rate] or []))
    for k in ['accuracy','macro_f1_4','edit','F1@10','F1@25','F1@50','actual_k']:
        d=[z[k+'_delta'] for z in pair if z['rate_fps']==rate]
        sm[k]=dict(mean=float(np.mean(d)),wins=int(sum(x>0 for x in d)),losses=int(sum(x<0 for x in d)),ties=int(sum(x==0 for x in d)),bootstrap95=boot(d))
    pair_summary.append(sm)
# Main CSV and paired CSV.
mainfields=list(rows[0].keys())
with (ROOT/'reports/main.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=mainfields);w.writeheader();w.writerows(rows)
pairfields=list(pair[0].keys()) if pair else []
with (ROOT/'reports/paired.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=pairfields);w.writeheader();w.writerows(pair)
# Curves.
fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
for ax,metric,title in zip(axes.ravel(),['accuracy','macro_f1','F1@25','F1@50'],['Accuracy','Macro-F1','F1@25','F1@50']):
    for fam,color in [('Uniform','#333333'),('Ours','#C44E52')]:
        rr=[x for x in rows if x['family']==fam]; rr.sort(key=lambda x:x['mean_k'])
        ax.plot([x['mean_k'] for x in rr],[x[metric] for x in rr],marker='o',color=color,label=fam)
    ax.set_title(title);ax.grid(True,alpha=.25)
for ax in axes[-1]:ax.set_xlabel('Actual mean unique K')
axes[0,0].set_ylabel('Score');axes[1,0].set_ylabel('Score');axes[0,0].legend()
fig.suptitle('CataFrame test91 compression efficiency (mean K per video)')
fig.tight_layout();fig.savefig(ROOT/'reports/budget_curves.png',dpi=220);fig.savefig(ROOT/'reports/budget_curves.pdf');plt.close(fig)
# Aggregate JSON and Markdown.
atomic_json(ROOT/'reports/main.json',rows,exclusive=False)
atomic_json(ROOT/'reports/paired_summary.json',pair_summary,exclusive=False)
atomic_json(ROOT/'reports/pair_deltas.json',pair,exclusive=False)
fail=json.loads((ROOT/'reports/FAILURE_RECORD.json').read_text()) if (ROOT/'reports/FAILURE_RECORD.json').exists() else dict(failures=[],count=0)
# Markdown tables.
def pct(x):return '' if x is None else f'{100*x:.2f}'
def md_table(cols,rs):
    out=['| '+' | '.join(cols)+' |','|'+'|'.join(['---' for _ in cols])+'|']
    for r in rs:out.append('| '+' | '.join(str(r[c]) for c in cols)+' |')
    return '\n'.join(out)
maincols=['method','completed','mean_k','accuracy','macro_f1','F1@25','F1@50','mean_gen_sec','mean_cached_selection_sec','peak_gib']
mainrs=[]
for r in rows:
    mainrs.append(dict(method=r['method'],completed=r['completed'],mean_k=f"{r['mean_k']:.2f}",accuracy=pct(r['accuracy']),macro_f1=pct(r['macro_f1']),**{'F1@25':pct(r['F1@25']),'F1@50':pct(r['F1@50'])},mean_gen_sec=f"{r['mean_gen_sec']:.2f}",mean_cached_selection_sec=f"{r['mean_cached_selection_sec']:.3f}",peak_gib=f"{r['peak_gib']:.2f}"))
abl=[x for x in rows if x['rate_fps']==.25]
ablrs=[]
for r in abl:
    ablrs.append(dict(method=r['method'],mean_k=f"{r['mean_k']:.2f}",accuracy=pct(r['accuracy']),macro_f1=pct(r['macro_f1']),**{'F1@25':pct(r['F1@25']),'F1@50':pct(r['F1@50'])}))
prs=[]
for s in pair_summary:
    prs.append(dict(rate=s['rate_fps'],videos=s['videos'],
                    acc_delta=f"{100*s['accuracy']['mean']:.2f}",acc_ci=f"[{100*s['accuracy']['bootstrap95']['ci95'][0]:.2f},{100*s['accuracy']['bootstrap95']['ci95'][1]:.2f}]",
                    macro_delta=f"{100*s['macro_f1_4']['mean']:.2f}",macro_ci=f"[{100*s['macro_f1_4']['bootstrap95']['ci95'][0]:.2f},{100*s['macro_f1_4']['bootstrap95']['ci95'][1]:.2f}]",
                    f25_delta=f"{100*s['F1@25']['mean']:.2f}",f25_ci=f"[{100*s['F1@25']['bootstrap95']['ci95'][0]:.2f},{100*s['F1@25']['bootstrap95']['ci95'][1]:.2f}]",
                    f50_delta=f"{100*s['F1@50']['mean']:.2f}",f50_ci=f"[{100*s['F1@50']['bootstrap95']['ci95'][0]:.2f},{100*s['F1@50']['bootstrap95']['ci95'][1]:.2f}]"))
md=f'''# CataFrame Chapter 6 efficiency report\n\nEvaluation: `{EVAL}`. Metrics are pooled except Edit (mean over videos); paired deltas and bootstrap intervals are per-video. Actual K is per-video and only summarized as a mean.\n\n## Main budget table\n\n{md_table(maincols,mainrs)}\n\n## Uniform minus is not used; paired Ours − Uniform\n\nThe table below reports Ours minus Uniform at the same per-video K.\n\n{md_table(['rate','videos','acc_delta','acc_ci','macro_delta','macro_ci','f25_delta','f25_ci','f50_delta','f50_ci'],prs)}\n\n## 0.25 fps core floor ablation\n\n{md_table(['method','mean_k','accuracy','macro_f1','F1@25','F1@50'],ablrs)}\n\n## Curves and records\n\n- `budget_curves.png` / `.pdf`: actual mean K versus Accuracy, Macro-F1, F1@25, F1@50.\n- `main.csv/json`, `paired.csv`, `paired_summary.json`, `per_video.csv`.\n- Failures: {fail['count']} recorded in `FAILURE_RECORD.json`.\n- Cached selection timing excludes cold DINO feature extraction; generation excludes model loading. Peak GPU memory is per-worker allocated peak.\n\nThe 0.25 fps arms reuse exact audited historical inputs. Lower budgets and the no-floor arm are new inference. No test-score-based parameter changes were made.\n'''
(ROOT/'reports/REPORT.md').write_text(md)
(ROOT/'CHAPTER6_EFFICIENCY_REPORT.md').write_text(md)
print('REPORT_COMPLETE',EVAL,flush=True)
