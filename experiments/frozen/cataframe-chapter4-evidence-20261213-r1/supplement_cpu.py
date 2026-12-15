import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import pathlib,json,hashlib,shutil,collections
import pandas as pd,numpy as np
from PIL import Image,ImageDraw
R=pathlib.Path(__file__).resolve().parent;E=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-chapter3-evidence-20261212-r1');rng=np.random.default_rng(20261213)
# Retain original records and evaluator protocol; no rewriting legacy output.
src=E/'evaluations/1797121554412480439'
(R/'e2_reused/evaluation').mkdir(exist_ok=True)
for p in src.iterdir():
 if p.is_file():shutil.copy2(p,R/'e2_reused/evaluation'/p.name)
for name in ['report_E2_cpu.py','evaluate_cpu_v2.py','common.py']:
 shutil.copy2(E/name,R/'provenance'/('E2_'+name))
for name in ['gt_target_instances.json','source_data_hashes.json','reuse_inventory.json']:
 shutil.copy2(E/'audit'/name,R/'provenance'/name)
ann=pathlib.Path('@@CATAFRAME_RAW_ANNOTATIONS@@')
# Find exact raw annotation source from archived E2 preparation script.
shutil.copy2(E/'prepare_cpu.py',R/'provenance/E2_prepare_cpu.py')
annotation_lines=[s for s in (E/'prepare_cpu.py').read_text().splitlines() if 'ann=' in s]
(R/'provenance/raw_annotation_pointer.txt').write_text('\n'.join(annotation_lines))
M=json.loads((src/'metrics.json').read_text());m=pd.DataFrame(M);inst=pd.read_csv(R/'e2_reused/E2_method_video_instance_audit.csv')
summary=[]
for method,sub in inst.groupby('method'):
 row=m[m.method==method].iloc[0].to_dict();row.update(n_instances=len(sub),sampled_instances=int((sub.selected_unique_frames>0).sum()),recovered_iou25=int(sub.match_iou25.sum()),unmatched_iou25=int((~sub.match_iou25).sum()));summary.append(row)
sumdf=pd.DataFrame(summary);sumdf.to_csv(R/'data/E2_four_budget_summary.csv',index=False)
# Quantify lag support and residual lag imbalance after original hierarchical aggregation.
df=pd.read_csv(R/'manifests/lag_matched_pairs.csv')
metrics=['cls_cos','local_median','local_q90','local_mean','aligned_local_mean']
residual=[];rows=[]
def hmean(ss,col,q=None):
 gp=ss.groupby(['phase_a','phase_b','instance_a','instance_b'])[col]
 ins=gp.mean() if q is None else gp.quantile(q)
 return float(ins.groupby(level=[0,1]).mean().mean())
for (comp,vid),ss in df.groupby(['comparison','video_id']):
 other='different' if comp=='same_vs_different' else 'recurrence'
 a=ss[ss.kind=='same_for_match'];b=ss[ss.kind==other]
 residual.append(dict(comparison=comp,video_id=vid,raw_same_lag_mean=a.lag_sec.mean(),raw_other_lag_mean=b.lag_sec.mean(),hierarchical_same_lag_mean=hmean(a,'lag_sec'),hierarchical_other_lag_mean=hmean(b,'lag_sec'),raw_mean_difference=a.lag_sec.mean()-b.lag_sec.mean(),hierarchical_mean_difference=hmean(a,'lag_sec')-hmean(b,'lag_sec'),lag_min=ss.lag_sec.min(),lag_max=ss.lag_sec.max(),common_lag_bins=ss.lag_bin.nunique(),pairs_per_side=len(a)))
 # Additional bin-conditioned effect: same original hierarchy inside common lag bin,
 # then equal lag bins and equal video. Both sides now share identical bin weights.
 for lag,ds in ss.groupby('lag_bin'):
  a=ds[ds.kind=='same_for_match'];b=ds[ds.kind==other]
  row=dict(comparison=comp,video_id=vid,lag_bin=lag,n_same=len(a),n_other=len(b),same_lag_mean=hmean(a,'lag_sec'),other_lag_mean=hmean(b,'lag_sec'))
  row.update({metric:hmean(a,metric,.5)-hmean(b,metric,.5) for metric in metrics});rows.append(row)
pd.DataFrame(residual).to_csv(R/'data/lag_residual_diagnostics.csv',index=False)
bins=pd.DataFrame(rows);bins.to_csv(R/'data/lag_conditioned_bin_effects.csv',index=False)
vids=bins.groupby(['comparison','video_id'])[metrics].mean().reset_index();vids.to_csv(R/'data/lag_conditioned_video_effects.csv',index=False)
res=[]
for comp,ss in vids.groupby('comparison'):
 for metric in metrics:
  vals=ss[metric].values;boot=rng.choice(vals,(2000,len(vals)),True).mean(1);res.append(dict(comparison=comp,metric=metric,n_videos=len(vals),effect=float(vals.mean()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975))))
ci=pd.DataFrame(res);ci.to_csv(R/'data/lag_conditioned_effect_cluster_ci.csv',index=False)
# Full event atlas PDF: all 50 fixed windows, ten/page, no source identifiers.
blank=pd.read_csv(R/'review_blind/annotations.csv');pages=[]
for start in range(0,len(blank),10):
 ids=blank.iloc[start:start+10].blind_id.tolist();page=Image.new('RGB',(800,48+224*len(ids)),'white');d=ImageDraw.Draw(page);d.text((12,10),'Blind event windows - unreviewed - before / center / after',fill='black')
 for j,bid in enumerate(ids):page.paste(Image.open(R/'review_blind'/f'{bid}.jpg'),(16,40+j*224))
 pages.append(page)
pages[0].save(R/'review_blind/event_atlas.pdf',save_all=True,append_images=pages[1:],resolution=100)
# Contact preview only first ten in randomized atlas order; no typicity interpretation.
pages[0].resize((600,int(pages[0].height*.75))).save(R/'figures/blind_event_atlas_preview.jpg')
archive=[]
for directory in ['cataframe-chapter3-e3-pairs-20261213-r1','cataframe-chapter3-e3-sparse-20261213-r1','cataframe-chapter3-e45-20261213-r1']:
 base=pathlib.Path('/tmp')/directory
 for p in base.rglob('*'):
  if p.is_file() and (p.suffix in ['.md','.json','.csv','.py']) and not any(x in p.parts for x in ['__pycache__','vendor','logs','events']):
   archive.append(dict(archive_directory=str(base),path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,preserved_in_place=True))
pd.DataFrame(archive).to_csv(R/'provenance/legacy_E3_E4_E5_archive_inventory.csv',index=False)
text='''\n\n## 来源复核与补充统计\n\n4.1四预算原始指标及覆盖/恢复计数（完整CSV为data/E2_four_budget_summary.csv，评测输入/输出与脚本在e2_reused/evaluation、provenance中）：\n\n```\n'''+sumdf[[c for c in ['method','mean_k','accuracy','macro_f1','edit','F1@10','F1@25','F1@50','n_instances','sampled_instances','recovered_iou25','unmatched_iou25'] if c in sumdf]].to_string(index=False,float_format=lambda x:f'{x:.4f}')+'''\n```\n\n4.2匹配统计的汇总审计：初版匹配在原始样本内平衡5秒lag-bin计数，但随后按实例/阶段等权会改变各bin权重。lag_residual_diagnostics.csv明确报告这个剩余不平衡，不能把初版效应叫作严格时间匹配。另提供不改变帧对样本的lag-bin内实例/阶段等权、再共同bin等权、最后视频等权的条件化结果；它对应另一明确定义的估计目标，不能择优选用。两个版本均保留。5秒bin内仍存在时间差与其他混杂。条件化结果：\n\n```\n'''+ci.to_string(index=False,float_format=lambda x:f'{x:.4f}')+'''\n```\n\n30秒衰减点只有8视频/33实例，随lag变化的可用实例集合不同；不可把折线全部变化归结为同一总体的时间因果效应。不同原阶段/重现组的n_instances统计为左侧锚实例数，完整两侧身份可在帧对manifest中核对。重现组包含5个不同实例对、4个后续真重现实例，来自3视频；不与映射后的14个表观重复混用。\n\nE3/E4/E5原目录均保持不变，归档文件逐项sha256清单见provenance/legacy_E3_E4_E5_archive_inventory.csv。本轮未把旧替换干预当作新章论证。\n'''
(R/'SUPPLEMENT.md').write_text(text)
with (R/'RESULTS_DRAFT.md').open('a') as f:f.write(text)
print('SUPPLEMENT_COMPLETE',len(archive),'archive files',flush=True)
