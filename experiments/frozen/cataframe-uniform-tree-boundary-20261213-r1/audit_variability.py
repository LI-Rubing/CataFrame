#!/usr/bin/env python3
"""Posthoc CPU audit; no new inference, selection or tuning."""
import pathlib,sys,json,csv
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,legacy_modules,MAP,atomic_json
_,ev,_=legacy_modules();methods=['uniform_common1fps','coverage_tree','boundary_tree'];keys=['accuracy','macro_f1','F1@25','F1@50'];out=ROOT/'reports/test';_,vmap=manifest('test')
gt={}
for row in csv.DictReader(open('@@CATAFRAME_ANNOTATIONS@@')):gt.setdefault(int(row['video_id']),[]).append(row)
vids=sorted(vmap);vids=[v for v in vids if vmap[v].get('split','test')=='test'];assert len(vids)==91
stats={m:[] for m in methods};sizes=[];preds={}
for vid in vids:
 v=vmap[vid];n=int(v['n_frames']);g=np.zeros(n,dtype=np.int32);orig=np.zeros(n,dtype=np.int32)
 for a in gt[vid]:
  s,e=int(a['start_frame']),int(a['end_frame'])+1;orig[s:e]=int(a['phase_id']);g[s:e]=MAP.get(int(a['phase_id']),0)
 known=orig>0;sizes.append(int(known.sum()));gr=ev['compress_runs'](g)
 for m in methods:
  p=next((ROOT/'results').glob(f'{m}__test__vid{vid}/attempt_*/prediction.json'));r=json.loads(p.read_text());preds[m,vid]=r;pr=ev['segments_to_frame_labels'](r['segments'],n,v['fps']);cm=np.bincount(g[known]*5+pr[known],minlength=25);runs=ev['compress_runs'](pr)
  fcounts=[]
  for t in [.25,.5]:tp,fp,fn,_=ev['segmental_f1'](runs,gr,t);fcounts.extend([tp,fp,fn])
  stats[m].append(np.concatenate([cm,[np.count_nonzero(pr[known]==g[known]),int(known.sum())],fcounts]))
stats={m:np.asarray(s,dtype=float) for m,s in stats.items()}
def score(s):
 s=np.atleast_2d(s);cm=s[:,:25].reshape(-1,5,5);tp=np.diagonal(cm,axis1=1,axis2=2)[:,1:];den=(cm.sum(axis=1)+cm.sum(axis=2))[:,1:];mf=np.divide(2*tp,den,out=np.zeros_like(tp),where=den!=0).mean(axis=1)
 vals=[s[:,25]/s[:,26],mf]
 for i in [27,30]:
  tp,fp,fn=s[:,i],s[:,i+1],s[:,i+2];d=2*tp+fp+fn;vals.append(np.divide(2*tp,d,out=np.zeros_like(tp),where=d!=0))
 return np.stack(vals,axis=1)
observed={m:score(s.sum(axis=0))[0] for m,s in stats.items()}
main={r['method']:r for r in json.loads((out/'main.json').read_text())}
for m in methods:
 assert np.allclose(observed[m],[main[m][k] for k in keys],rtol=0,atol=1e-12)
rng=np.random.default_rng(20261213);b=5000;ids=rng.integers(0,len(vids),size=(b,len(vids)));w=np.zeros((b,len(vids)),dtype=float);np.add.at(w,(np.arange(b)[:,None],ids),1.)
boot={m:score(w@s) for m,s in stats.items()};summ=[]
for cand,ref in [('coverage_tree','uniform_common1fps'),('boundary_tree','uniform_common1fps'),('boundary_tree','coverage_tree')]:
 row=dict(candidate=cand,reference=ref,videos=91,resamples=b,seed=20261213,metrics={})
 for i,k in enumerate(keys):
  d=(boot[cand][:,i]-boot[ref][:,i])*100;leave=[]
  for j in range(len(vids)):
   a=score(stats[cand].sum(axis=0)-stats[cand][j])[0,i];z=score(stats[ref].sum(axis=0)-stats[ref][j])[0,i];leave.append((a-z)*100)
  row['metrics'][k]=dict(observed_delta_pp=float(100*(observed[cand][i]-observed[ref][i])),paired_video_bootstrap95_percentile_pp=np.quantile(d,[.025,.975]).tolist(),leave_one_video_out_delta_range_pp=[float(min(leave)),float(max(leave))],most_negative_omission_video=vids[int(np.argmin(leave))],most_positive_omission_video=vids[int(np.argmax(leave))])
 summ.append(row)
atomic_json(out/'variability.json',dict(posthoc=True,scope='Paired video resampling of existing test91; conditional case-sampling uncertainty, NOT inference rerun variance or prospective confirmation. No multiplicity correction.',comparisons=summ,video_ids=vids,annotated_frame_counts=sizes),exclusive=False)
# How much the same-K boundary setting actually changed its flexible input.
changes=[]
for vid in vids:
 a=preds['coverage_tree',vid]['sampling']['frame_indices'];z=preds['boundary_tree',vid]['sampling']['frame_indices'];ta=json.loads((ROOT/'trees'/f'coverage_tree__test__vid{vid}.json').read_text());tb=json.loads((ROOT/'trees'/f'boundary_tree__test__vid{vid}.json').read_text());anchors={tuple(p) for p in ta['anchor_source_pairs']};pa={tuple(a[i:i+2]) for i in range(0,len(a),2)};pb={tuple(z[i:i+2]) for i in range(0,len(z),2)};flexa=pa-anchors;flexb=pb-anchors
 changes.append(dict(video_id=vid,k=len(a),frame_set_replacement_fraction=1-len(set(a)&set(z))/len(a),flex_pair_replacement_fraction=1-len(flexa&flexb)/len(flexa),coverage_segments=len(preds['coverage_tree',vid]['segments']),boundary_segments=len(preds['boundary_tree',vid]['segments'])))
atomic_json(out/'input_change.json',dict(mean_frame_replacement_fraction=float(np.mean([x['frame_set_replacement_fraction'] for x in changes])),mean_flex_pair_replacement_fraction=float(np.mean([x['flex_pair_replacement_fraction'] for x in changes])),rows=changes),exclusive=False)
lines=['# 为什么数值会变化：test91事后CPU审计','', '本审计只读已有输入和预测，不重跑GPU、不修改方法。下面区间是按视频配对重采样5000次的百分位95%区间，描述这91例的病例抽样不确定性；不能当同输入推理随机性，也不是额外独立验证，未作多重比较校正。','', '| 对比 | 指标 | 汇总变化/pp | 配对视频bootstrap95%区间/pp | 留一视频后变化范围/pp |','|---|---|---:|---:|---:|']
for s in summ:
 for k,d in s['metrics'].items():
  ci=d['paired_video_bootstrap95_percentile_pp'];lo=d['leave_one_video_out_delta_range_pp'];lines.append(f"| {s['candidate']} - {s['reference']} | {k} | {d['observed_delta_pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | [{lo[0]:+.2f}, {lo[1]:+.2f}] |")
frame=np.mean([x['frame_set_replacement_fraction'] for x in changes]);flex=np.mean([x['flex_pair_replacement_fraction'] for x in changes]);lines+=['', f'coverage与boundary两臂虽仅lambda从0改为.25，但平均替换了{100*frame:.2f}%全部输入帧、{100*flex:.2f}%灵活预算帧对。因此它不是同一输入的一次小扰动，而是一个离散选帧方案。单次运行无法测量同输入重跑方差。','', '长视频在pooled帧指标中权重更大，Macro-F1还取决于全体混淆矩阵，不能把逐视频均值代替主表汇总值。F1@25/50还存在IoU跨阈值的离散跳变。验证集只有10例，不能假定其增益幅度直接推广到91例。','', '完整充分统计重算已与主表四项指标逐项核对；未发现报告汇总错误。原始数据见variability.json、input_change.json和paired_summary.json。']
(out/'VARIABILITY.md').write_text('\n'.join(lines)+'\n')
print('INPUT_REPLACEMENT',100*frame,100*flex)
for s in summ:print(json.dumps(s))
