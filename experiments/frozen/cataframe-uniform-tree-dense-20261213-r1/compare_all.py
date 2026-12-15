#!/usr/bin/env python3
import pathlib,json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=pathlib.Path(__file__).resolve().parent
rows=json.loads((r/'reports/main.json').read_text());ref=json.loads((r/'reports/efs_reference.json').read_text());assert ref['all_input_checks_pass'];efs=ref['metric'];rows=[rows[0],efs,*rows[1:]]
labels=['Uniform','EFS-paper reimplementation','Tree dense2 → K','Tree dense4 → K'];keys=['accuracy','macro_f1','edit','F1@10','F1@25','F1@50','primary_aggregate']
lines=['# 等预算选帧：val10','', '本轮修正比较轴：从更密的均匀骨架选回原始Uniform的逐视频K，而不是从原始K继续减帧。三组新报告均为10例，EFS为通过输入协议核验的历史10例参考。','', '| 方法 | 稠密骨架均帧数 | 输出均帧数 | Acc | Macro-F1 | Edit | F1@10 | F1@25 | F1@50 | 综合 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for label,x in zip(labels,rows):
 dense=x.get('mean_dense_candidates');ds=f'{dense:.1f}' if dense else '共同1fps池'
 lines.append(f"| {label} | {ds} | {x['mean_k']:.1f} | "+' | '.join(f'{100*x[k]:.2f}' for k in keys)+' |')
lines+=['','综合 = pooled Macro-F1、mean-video Edit、pooled F1@25/F1@50等权平均。','', '结论：候选预算修正合理，但当前tree合并/代表帧规则在同输出K下仍未优于Uniform。dense2虽提升Acc，但Edit及分段F1退化；不能据Acc宣称方法成功。两版均保留公开，不依据失败test91调参或选择新test结果。','', '每个视频K完全一致（范围62–216，均值121.8），约125仅是数据集预算均值。dense2候选243.6均帧，dense4为486.8均帧；后者对池不足4K的视频取真实池大小。所有候选都来自冻结1fps池。','', '操纵和残差：候选帧对span随密度改变，真实时间及帧对内成员不伪造；代表帧可能聚集而使覆盖不均匀。dense2最大采样间隔38.04秒，dense4为45.08秒。这些是数值观察，不能独立证明退化原因。','', '输出失败：dense2 vid288输出24段；dense4 vid921输出31段，存在反复类别切换。原始输出及输入保存在results目录，未经人工医学语义核验。','', '20条新推理0失败、0解析错误；10条Uniform复用。所有新输入审计与冻结源码/selection hash通过。EFS-paper为paper reimplementation，并非官方实现；其10例K、候选池归属、视频hash、模型、prompt、processor及时间戳检查通过，worker源码SHA与本轮完全一致。','', '本阶段只跑val10，尚未跑新test91。此前test91已被查看，不声称未暴露测试。所有选择只读无标签特征，GT仅在推理完成后的评测使用。','', '成本：本轮DINO特征全部复用，selection时间不含冷提取。相同K并不保证总推理时间相同。','', '产物：main.csv/json；efs_reference.json（含原指标路径和逐视频协议审计）；paired.csv、paired_summary.json；../evaluations/；../audit/；../events/VAL_FREEZE.json；../trees/；../selections/；../results/。']
(r/'reports/COMPARISON.md').write_text('\n'.join(lines)+'\n')
with (r/'reports/combined.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['method','N','mean_k']+keys)
 for label,x in zip(labels,rows):w.writerow([label,x['completed'],x['mean_k']]+[x[k] for k in keys])
fig,ax=plt.subplots(figsize=(12,4.8),layout='constrained');pos=np.arange(len(keys))
for i,x in enumerate(rows):ax.bar(pos+(i-1.5)*.2,[100*x[k] for k in keys],width=.2,label=labels[i])
ax.set_xticks(pos,['Acc','Macro-F1','Edit','F1@10','F1@25','F1@50','Primary']);ax.set_ylabel('Score (%)');ax.set_title('val10: same per-video output K (mean121.8), denser tree candidates');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);fig.savefig(r/'reports/combined.png',dpi=180);plt.close(fig)
print('COMPARISON_COMPLETE')
