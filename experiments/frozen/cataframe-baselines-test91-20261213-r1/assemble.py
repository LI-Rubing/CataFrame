import csv,json,pathlib,time,sys
R=pathlib.Path(__file__).resolve().parent
base=list(csv.DictReader((R/'previous_main.csv').open()))
metrics=['accuracy','macro_f1','F1@25','F1@50','edit','F1@10']
assert len([r for r in base if r['method']=='uniform_common1fps'])==1
u=next(r for r in base if r['method']=='uniform_common1fps')
paired=[]
for run,methods,note in [('@@CATAFRAME_RUNS_ROOT@@/cataframe-videosum-20261213-r1',['videosum_inception','videosum_uid','videosum_scda'],'VideoSum v0.0.8 official code on shared pool; exact FID weights; smoothing0 seed0'),('@@CATAFRAME_RUNS_ROOT@@/cataframe-prism-test91-20261213-r1',['prism_official_qwen_fixedk'],'Rajpal PRISM official-code adaptation; Qwen32B labels; fixedK dense ranking; not exact paper reproduction')]:
 p=pathlib.Path(run)/'reports/test/main.json'
 if not p.exists() and '--allow-partial' in sys.argv:continue
 rows=json.loads(p.read_text());by={r['method']:r for r in rows}
 pairpath=pathlib.Path(run)/'reports/test/paired.csv'
 for row in csv.DictReader(pairpath.open()):paired.append({k:v for k,v in row.items() if 'aggregate' not in k})
 control=by['uniform_common1fps'];assert control['completed']==91
 assert all(abs(100*control[k]-float(u[k]))<1e-8 for k in metrics)
 for m in methods:
  a=by[m];assert a['completed']==a['expected']==91 and not a['missing_video_ids'];assert not any(r['method']==m for r in base)
  label={'videosum_inception':'VideoSum-Inception','videosum_uid':'VideoSum-UID','videosum_scda':'VideoSum-SCDA','prism_official_qwen_fixedk':'PRISM（Qwen标签／固定K适配）'}[m]
  base.append(dict(group='common_pool_125',method=m,label=label,n=91,mean_k=a['mean_k'],**{k:100*a[k] for k in metrics},source=str(p),note=note))
fields=list(base[0]);out=R/'test91_all.csv'
with out.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(base)
(R/'test91_all.json').write_text(json.dumps(base,ensure_ascii=False,indent=2))
if paired:
 with (R/'paired_all.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
lines=['# Test91 approximately125-frame comparison','','One Uniform only. No composite score or weighted ranking. Earlier methods retain their individual adaptation and candidate-pool limitations; this is not a claim of strict unified official SOTA reproduction. New VideoSum/PRISM inputs are checked against the same common-pool Uniform.','','| Method | N | K | Acc | Macro-F1 | F1@25 | F1@50 |','|---|---:|---:|---:|---:|---:|---:|']
for r in base:lines.append('| '+r['label']+f" | {int(r['n'])} | {float(r['mean_k']):.2f} | "+' | '.join(f'{float(r[k]):.2f}' for k in metrics[:4])+' |')
lines+=['','Edit and F1@10 are auxiliary columns in test91_all.csv. These are pooled main-table metrics except Edit (mean over videos); per-video paired mean changes must not be substituted for pooled changes.','', 'All selections and raw responses remain in the source run directories. No test-driven adjustment was applied to the new baselines.']
(R/'TEST91_ALL.md').write_text('\n'.join(lines)+'\n')
status=dict(time=time.time(),rows=len(base),sources=[r['source'] for r in base],partial='--allow-partial' in sys.argv)
(R/('TABLE_STATUS.json' if status['partial'] else 'COMPLETE.json')).write_text(json.dumps(status,indent=2))
print('\n'.join(lines))
