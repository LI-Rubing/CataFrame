#!/usr/bin/env python3
"""Compile existing test91 evidence only. No inference or score tuning."""
from pathlib import Path
import json,csv,hashlib
OUT=Path(__file__).resolve().parent;WORK=OUT.parent
sources={};rows=[]
def read(rel):
 p=WORK/rel;sources[rel]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest());return json.loads(p.read_text())
oldpath='cataframe-uniform-tree-test91-20261213-r1/reports/main.json'
newpath='cataframe-uniform-tree-boundary-20261213-r1/reports/test/main.json'
efspath='cataframe-efs-20261213-r1/artifacts/test_efs_paper_20261213T130017Z/metrics.json'
old={r['method']:r for r in read(oldpath)};new={r['method']:r for r in read(newpath)};efs=read(efspath)[0]
assert all(new['uniform_common1fps'][k]==old['uniform_common1fps'][k] for k in ['accuracy','macro_f1','F1@25','F1@50','edit','F1@10','mean_k'])
keys=['accuracy','macro_f1','F1@25','F1@50','edit','F1@10']
def add(group,label,r,source,note):
 assert r['completed']==r['expected']==91
 rows.append(dict(group=group,method=r['method'],label=label,n=91,mean_k=r['mean_k'],**{k:100*r[k] for k in keys},source=source,note=note))
add('common_pool_125','Uniform（共同1fps池）',new['uniform_common1fps'],newpath,'精确复用已审计Uniform输入')
add('common_pool_125','Uniform覆盖保底＋Tree',new['coverage_tree'],newpath,'约500候选→125；约一半原Uniform帧对固定；剩余Tree选择；lambda0')
add('common_pool_125','覆盖保底＋Tree＋视觉变化偏好',new['boundary_tree'],newpath,'同覆盖及预算；lambda.25；视觉代理未获语义验证')
add('common_pool_125','EFS-paper（论文重实现）',efs,efspath,'共同1fps池；实际K略不足；非官方代码，不能称逐视频严格同K')
for mid,label in [('uniform75','Uniform75'),('uniform_pair75','Uniform帧对删减75'),('tree75','旧Tree75')]:add('common_pool_94',label,old[mid],oldpath,'约94帧压缩预算；旧Tree候选骨架先由125帧Uniform产生' if mid=='tree75' else '旧Tree75的相同K对照')
histrel='cataframe-rel4-launch-20261212/test32b_final_retrieval_20261212_r1/test32b_main_table.csv';p=WORK/histrel;sources[histrel]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest())
for x in csv.DictReader(p.open()):
 assert int(x['completed'])==int(x['expected'])==91
 rows.append(dict(group='historical_reference',method=x['method'],label=x['method'],n=91,mean_k=float(x['K_mean']),accuracy=float(x['accuracy_known_timeline']),macro_f1=float(x['macro_f1_4']),**{k:float(x[k]) for k in ['F1@25','F1@50','F1@10']},edit=float(x['edit_mean']),source=histrel,note='历史主表参考；候选/原始采样协议未统一为当前共同池，不与当前组混作严格受控排名'))
retired=[]
for rel,label in [('cataframe-efs-20261213-r1/artifacts/test_ours_20261213T130634Z/metrics.json','历史Ours v1'),('cataframe-efs-20261213-r3/artifacts/test_v3_20261213T133333Z/metrics.json','历史Ours v3')]:
 for r in read(rel):
  assert r['completed']==91
  retired.append(dict(label=label,method=r['method'],mean_k=r['mean_k'],**{k:100*r[k] for k in keys},source=rel,note='局部patch池化实现错误；数值保留，不作为书面局部损失方法的有效证据'))
with (OUT/'main.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
(OUT/'main.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n');(OUT/'SOURCES.json').write_text(json.dumps(sources,indent=2,ensure_ascii=False)+'\n')
def table(rs):
 lines=['| 方法 | 实际K均值 | Accuracy | Macro-F1 | F1@25 | F1@50 |','|---|---:|---:|---:|---:|---:|']
 for r in rs:lines.append(f"| {r['label']} | {r['mean_k']:.2f} | "+' | '.join(f'{r[k]:.2f}' for k in ['accuracy','macro_f1','F1@25','F1@50'])+' |')
 return lines
lines=['# 已完成test91结果总表','', '所有行均为91例，分数单位%。按实验协议分组，不做跨预算综合排名。Edit和F1@10单列辅助表，不计算综合分。','', '两版Tree的区别：旧Tree75由约125帧Uniform骨架压到93.60帧；覆盖保底Tree从约500候选选到124.88帧，同时保留约一半原始Uniform帧对及首尾。因候选密度、预算、覆盖策略同时变化，两者的分差不能归于单一因素。','', '原稠密Tree（250/500→125、无固定Uniform保底）仅有val10结果，尚无test91结果；因此不列入此表。','', '当前共同池、约125输出预算：','']+table([r for r in rows if r['group']=='common_pool_125'])
lines+=['', 'EFS-paper实际K略低于目标，必须保留实际K；不冒充逐视频等K对照。Uniform、coverage_tree和boundary_tree逐视频K完全一致。','', '共同池、约94输出预算：','']+table([r for r in rows if r['group']=='common_pool_94'])
lines+=['', '历史主表参考（协议不同，单独展示）：','']+table([r for r in rows if r['group']=='historical_reference'])
lines+=['', '历史Uniform0.25fps为53.07 Acc，当前common1fps子集Uniform为52.49；此前逐位核查证明它们选中的原始帧不同，不是同输入重跑波动。其他历史方法的采样/候选协议也未在本次整理中统一重跑，不作严格共同池排名。方法名按已有artifact保留，不据名称声称官方复现。','', '辅助指标：','', '| 方法 / 组 | Edit | F1@10 |','|---|---:|---:|']
for r in rows:lines.append(f"| {r['label']} / {r['group']} | {r['edit']:.2f} | {r['F1@10']:.2f} |")
lines+=['', '已作废的局部patch方法解释，数值仅历史留档：','']+table(retired)
lines+=['', '这两条历史Ours存在已记录的patch池化错误，不视作正确局部方法的复现或消融。详见 ../cataframe-uniform-tree-20261213-r1/audit/HISTORICAL_PATCH_CORRECTION.md。','', '全部采用既有rel4评测口径，原阶段6/9合并；不能解释成完整10阶段成绩。现有PRISM-FL与Rajpal PRISM身份不同，且本轮没有定位可纳入的正确目标PRISM test91结果，不混入此表。PR6是另一任务且结果未定位，不混入。','', '来源路径及内容SHA见SOURCES.json；main.csv/json保存18条正式/参考结果；全部值由现有产物读取，没有新推理或覆盖旧结果。']
# Same91 video comparison, descriptive only because both budget and selector changed.
op='cataframe-uniform-tree-test91-20261213-r1/evaluations/test_20261213T142229Z/per_video.json';np='cataframe-uniform-tree-boundary-20261213-r1/evaluations/test_20261213T145401Z/per_video.json';oa={r['video_id']:r for r in read(op) if r['method']=='tree75'};na={r['video_id']:r for r in read(np) if r['method']=='coverage_tree'};assert set(oa)==set(na) and len(oa)==91
pairs=[]
for vid in sorted(oa):
 a,b=na[vid],oa[vid];z=dict(video_id=vid,old_tree75_k=b['actual_k'],new_coverage_tree_k=a['actual_k'])
 for k,key in [('accuracy','accuracy_known_timeline'),('macro_f1','macro_f1_4'),('F1@25','F1@25'),('F1@50','F1@50')]:z[k+'_delta_pp']=100*(a[key]-b[key])
 pairs.append(z)
with (OUT/'tree_versions_paired.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=pairs[0].keys());w.writeheader();w.writerows(pairs)
(OUT/'SOURCES.json').write_text(json.dumps(sources,indent=2,ensure_ascii=False)+'\n');(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('REPORT_COMPLETE',len(rows),'main/reference rows,',len(retired),'retired rows,91 paired videos')
