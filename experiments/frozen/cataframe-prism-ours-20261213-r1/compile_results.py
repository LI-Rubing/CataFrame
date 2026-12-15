#!/usr/bin/env python3
from __future__ import annotations
import glob,json,pathlib,csv
HERE=pathlib.Path(__file__).resolve().parent
eval_dir=pathlib.Path(sorted(glob.glob(str(HERE/'evaluations/prism_ours_*')))[-1])
arm_metrics={r['method']:r for r in json.loads((eval_dir/'metrics.json').read_text())}
pairs={r['comparison']:r for r in json.loads((eval_dir/'pair_summary.json').read_text())}
sota_all=json.loads((pathlib.Path('cataframe-rel4-launch-20261212/final_results_20261212T221014Z/metrics.json')).read_text())
sota={r['method']:{'accuracy':r['accuracy_known_timeline'],'macro_f1':r['macro_f1_4'],'edit':r['edit_mean'],'F1@10':r['F1@10'],'F1@25':r['F1@25'],'F1@50':r['F1@50'],'mean_k':None} for r in sota_all if r['split']=='val' and r['method'] in {'uniform0.25fps','ktv_stage1','maxinfo_fast','medr_reimpl','surg_adaptive','qca_hf_blip','dafs_upstream','focus_blip_hf','blip_topk_hf'}}
context={
 'scope':'existing 32B four-class val results; candidate-pool/grid differences remain',
 'methods':sota,
 'not_strictly_paired':True,
}
(HERE/'SOTA_CONTEXT.json').write_text(json.dumps(context,indent=2,ensure_ascii=False)+'\n')
summary={
 'status':'completed',
 'jobs_completed':30,
 'jobs_failed':0,
 'parse_errors':sum(r['parse_errors'] for r in arm_metrics.values()),
 'output_limit_hits':sum(r['output_limit_hits'] for r in arm_metrics.values()),
 'methods':arm_metrics,
 'paired':pairs,
 'sota_context':context,
 'evaluation_dir':str(eval_dir),
 'decision':'park_current_ours_v1_after_negative_inconclusive_pilot',
 'decision_reason':[
  'Ours loses to the same-pool Uniform control on paired per-video Accuracy and Macro-F1 (4 wins, 6 losses).',
  'Ours improves F1@10 but its paired F1@25 and F1@50 are lower because most videos tie; aggregate gains come from long videos 295 and 921.',
  'PRISM is worse than Uniform on 7/10 videos for Accuracy and 8/10 for Macro-F1, with a much larger temporal gap.',
  'Ours beats PRISM on Accuracy in 6/10 videos, but not on Macro-F1 (5/5); this pilot validates the implementation, not a stable method effect.',
 ],
}
(HERE/'RESULT_SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
methods_for_table=['ours','prism_fl','uniform_pool','uniform0.25fps','maxinfo_fast','medr_reimpl','qca_hf_blip','dafs_upstream','focus_blip_hf']
rows=[]
for m in methods_for_table:
 if m in arm_metrics:
  r=arm_metrics[m];rows.append({'method':m,'source':'same_run','mean_k':r['mean_k'],'accuracy':r['accuracy'],'macro_f1':r['macro_f1'],'edit':r['edit'],'F1@10':r['F1@10'],'F1@25':r['F1@25'],'F1@50':r['F1@50']})
 elif m in sota:
  r=sota[m];rows.append({'method':m,'source':'sota_context',**r})
with (HERE/'comparison_table.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=[
'# PRISM and Ours pilot',
'',
'## Verdict',
'',
'The 30-job pilot completed with 30/30 predictions, zero parse errors, and zero output-limit hits. The implementation is valid, but the current Ours v1 is not promoted: it beats the same-pool Uniform control on pooled long-video metrics, yet loses in paired per-video Accuracy and Macro-F1 (4 wins, 6 losses).',
'',
'## Methods',
'',
'- **PRISM-FL:** in-house PRISM-family weighted facility-location mixture over DINOv2/CLIP visual coverage, with frozen BLIP-ITM relevance as query weights and a small novelty term. This is an explicit adaptation, not a bitwise official SubModLib reproduction.',
'- **Ours v1:** even-ranked uniform anchors remain fixed; only the odd frame in each temporal pair may move inside a true-seconds window that preserves the Uniform maximum gap. Half of movable slots use query evidence, DINO/CLIP/pixel change, quality, within-pair contrast, and time-separated visual-cluster coverage.',
'- **Uniform-pool:** same videos, candidate pool, K, processor geometry, prompt, timestamps, and model as PRISM/Ours.',
'',
'## Selection audit',
'',
]
sel={r['method']:r for r in json.loads((HERE/'audit/summary.json').read_text())}
for m in ['uniform_pool','prism_fl','ours']:
 r=sel[m]
 lines.append(f"- `{m}`: zero-covered {r['zero_selected']}/54, at least 4 frames {r['at_least_4']}/54, both boundaries ≤2s {r['both_boundaries_2s']}/54, both boundaries ≤5s {r['both_boundaries_5s']}/54, mean max gap {r['mean_video_max_gap_sec']:.3f}s.")
lines += [
'',
'PRISM retains no zero-covered GT instances in this val set, but its average maximum temporal gap is 20.56s. Ours matches Uniform at 5.032s.',
'',
'## Main results',
'',
'| Method | Source | Mean K | Accuracy | Macro-F1 | Edit | F1@10 | F1@25 | F1@50 |',
'|---|---|---:|---:|---:|---:|---:|---:|---:|',
]
for r in rows:
 lines.append(f"| {r['method']} | {r['source']} | {r['mean_k'] if r['mean_k'] is not None else '—'} | {100*r['accuracy']:.2f}% | {100*r['macro_f1']:.2f}% | {100*r['edit']:.2f}% | {100*r['F1@10']:.2f}% | {100*r['F1@25']:.2f}% | {100*r['F1@50']:.2f}% |")
lines += [
'',
'The SOTA rows are context only: they share the model, prompt, target K and evaluation code but not exactly the same candidate grid for every method. Do not treat them as a strict paired ranking.',
'',
'## Paired effects',
'',
'| Comparison | Accuracy mean Δ / W-L | Macro-F1 mean Δ / W-L | Edit mean Δ / W-L | F1@25 mean Δ / W-L |',
'|---|---:|---:|---:|---:|',
]
for key,label in [('ours_minus_uniform_pool','Ours − Uniform'),('prism_fl_minus_uniform_pool','PRISM − Uniform'),('ours_minus_prism_fl','Ours − PRISM')]:
 p=pairs[key]
 def cell(metric):
  q=p[metric];return f"{100*q['mean_delta']:+.2f} pp / {q['wins']}-{q['losses']}"
 lines.append(f"| {label} | {cell('accuracy')} | {cell('macro_f1')} | {cell('edit')} | {cell('F1@25')} |")
lines += [
'',
'Ours gains are concentrated in videos 295 and 921; it loses on 846, 847, 883 and 896. This is evidence of unstable per-video behavior, not a broad improvement. PRISM is consistently weak against Uniform. Ours clearly improves F1@10 over PRISM but does not establish majority superiority in Macro-F1 or F1@50.',
'',
'## Decision',
'',
'Keep both implementations and raw outputs as reproducible baselines. Do not expand this configuration or tune it on val10. A next method iteration should change the interface or candidate construction behind the observed repeated-phase/output-collapse cases and the 846/847/883/896 regressions, then be tested with a newly frozen protocol.',
'',
'## Artifacts',
'',
'- `selections/`: 30 frozen PRISM/Ours/Uniform selections.',
'- `manifests/`: val manifest and model hash manifest.',
'- `audit/`: selection coverage, GT-instance audit, and freeze hashes.',
'- `evaluations/`: exact per-video metrics, instance diagnostics and paired deltas.',
'- `results/`: raw model outputs, prompts, interface audits and predictions.',
'- `SOTA_CONTEXT.json` and `comparison_table.csv`: contextual SOTA comparison.',
'- `REMOTE_PROCESSOR_GATE.json`: all 30 processor/grid/timestamp checks.',
]
(HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print(eval_dir)
print(HERE/'RESULTS.md')
