"""Render findings from existing four-class validation outputs only."""
import csv,json,collections,hashlib,pathlib
from PIL import Image,ImageDraw
P=pathlib.Path(__file__).parent/'artifacts'
summary=json.loads((P/'SUMMARY.json').read_text())
details=json.loads((P/'curve_analysis_details.json').read_text())
curve=list(csv.DictReader((P/'four_class_uniform_curve.csv').open()))
metrics={x['method']:x for x in json.loads((P/'metrics_val_only.json').read_text())}
records=json.loads((P/'source_records_val_only.json').read_text())
instances=list(csv.DictReader((P/'gt_instance_audit.csv').open()))
base=[x for x in instances if x['method']=='uniform0.25fps']
def pct(x):return f'{float(x)*100:.2f}'
text=['# 四类全视频 val10：输入压缩与证据保留分析',
'本次实际执行 CPU 分析；读取 11 配置×10 台 validation 的 110 份已有预测和已有 JPEG、DINO/CLIP 特征，以及 6 份已有等 K uniform 对照。没有启动 GPU、重选帧、下载模型、调用 API 或读取 test 预测；未删除或改写旧产物。',
'\n## 核心问题与本轮能回答的范围',
'研究减少输入时哪些证据仍被表示，以及类别识别、实例和时间定位如何变化。阶段标签是操作理解的代理，不能代替器械—组织交互标注。现有结果可以描述关联、定位反例；尚不能测出单帧的因果保留价值或证明安全替代。',
'\n## 先核验任务和协议',
'固定 32B、v2 prompt、完整视频单次输入。四类是 Rhexis、Phaco、I/A（合并原阶段6与9）、IOL；其他有标注阶段为背景。主 accuracy 包含背景假阳性；Macro-F1 固定四个目标类。GT 仅在事后分析中使用。',
'完整 prompt 明确允许重复、缺失、回退；仅要求时间区间按时间排序，没有要求类别按1→4排列，也没有固定输出段数。背景规则是“you may leave gaps or omit them”，允许留空但不强制；协议影响仍未排除。',
'已有接口审计的110份记录：无解析错误、invalid、截断至输出token上限或区间clamp；原始回答与解析结果一致。原始indices/fps、时间token及网格结构自洽，但这不等于跨设置的实际空间尺寸一致。源GT的临床语义对齐尚未经独立专家核验。',
'\n## 四类 uniform 曲线：三档均为完整 val10',
'|fps|平均实际帧数|Accuracy %|Macro-F1 %|Edit %|F1@10 %|F1@25 %|F1@50 %|平均输入tokens|',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for x in curve:
 text.append('|'+ '|'.join([x['fps'],f"{float(x['mean_k']):.1f}"]+[pct(x[k]) for k in ['accuracy','macro_f1','edit','F1@10','F1@25','F1@50']]+[f"{float(x['mean_input_tokens']):.0f}"] )+'|')
text += ['\n### 重要混杂：1 fps 的四台视频再次被 processor 缩小',
'采样记录的 resized_resolution 都是256×192；最终 processor_resolution 才反映真实输入。0.25/0.5fps 全部为256×192；1fps 的288变为192×160、295变为224×160、856和921变为192×128。帧数与空间尺寸同时变化，所以旧全体曲线不能归因于纯时间压缩，也不能据此宣称“更多帧有害”。',
'实际尺寸始终一致的六台：350、810、846、847、883、896。其三档 pooled Macro-F1 是54.32→54.37→58.46%。这是按接口记录分层的敏感性分析，视频组成不同，不能证明尺寸变化造成下降；全val10仍是主结果。',
'去掉921仅作为单视频影响检查，三档 Macro-F1 为56.25→55.32→61.18%。不据此删除921。921在1fps原始回答给出51段，其中后半反复按约10秒交替输出I/A与IOL；0.25/0.5fps均为4段。其Macro-F1为48.39→68.44→12.74%。输入15164tokens、输出1847tokens，未达到保存的上下文上限262144或输出上限4096；没有证据称它是上下文溢出。尺寸、表征与序列输出等竞争解释未被隔离。',
'四类F1：0.25fps的Rhexis/Phaco/I/A/IOL为59.07/79.74/55.26/25.72%；0.5fps为63.13/80.91/56.45/29.45%；1fps为55.78/73.49/55.10/28.94%。不能把类别差异归为时长效应；类别与时长相关。',
'\n## 选择覆盖与预测失败分开统计',
'每方法54个GT目标阶段实例；共594条method×video×GT实例审计。左闭右开区间；同类IoU≥0.25一对一最大匹配数，再最大化IoU。',
'|方法（均为当前适配实现）|平均实际K|Macro-F1 %|阶段零选帧 /54|已选帧但未匹配 /已覆盖|平均每视频最大空档秒|',
'|---|---:|---:|---:|---:|---:|']
for s in summary['methods']:
 text.append(f"|{s['method']}|{s['mean_k']:.1f}|{pct(s['macro_f1'])}|{s['zero_selected_instances']}/54|{s['covered_but_unmatched']}/{s['covered_instances']}|{s['mean_max_gap_sec']:.2f}|")
text += ['零选帧和已覆盖但未匹配不是全部错误类型。宽泛预测可能在零选帧实例也通过IoU门槛；区间内有帧亦不保证帧具有识别证据。错误flag可重叠，不能相加当作互斥分解。',
'\n### 可核查实例与反例',
'- 视频288，IOL GT为[516.72,559.56)。uniform选10帧，但该区间预测为I/A；KTV选18帧、QCA选11帧，两者输出IOL[470,680)，类别覆盖对但IoU仅0.204，边界严重外扩。这是同一实例的两种不同失败，不能统称“漏选”。',
'- 成功对照：视频288，Phaco GT[135.48,363.32)。uniform/KTV/QCA分别57/39/55帧，最佳同类IoU为0.877/0.904/0.919。较少帧也能成功，但未控制具体替换，不能据此宣称另外18帧均可安全删除。',
'- 互补成功：视频295，I/A GT[336,389.76)。uniform/KTV/QCA选13/16/13帧；只有QCA匹配，IoU0.717；前两者在该段主预测为Phaco。说明数量相同也可产生不同结果；尚不能将差异归因于某一帧。',
'- 反对预设QCA最好：视频288的后次I/A，uniform通过IoU25，KTV/QCA均预测为IOL；54实例中，三者全部匹配12个、全部失败16个、至少一种成功38个。该并集只用于诊断，不是可部署oracle结果。',
'\n## 时长和重复：报告混杂，不能先写成医学规律',
'54个目标实例：10–30秒14个、30–60秒22个、≥60秒18个；没有<10秒目标实例，不支持关于亚秒/极短阶段的结论。uniform0.25的匹配数分别5/14、7/22、14/18；FOCUS零选帧分别10/14、3/22、1/18。类别、持续时长和视频共同变化，不能据此建立时长因果解释。',
'按rel4类别定义有14个重复实例，uniform0.25/0.5/1fps匹配为1/14、3/14、5/14；首次实例为25/40、26/40、29/40。但全部14个重复都属于I/A：其中10个来自原阶段9并入原阶段6，只有4个是真正再次出现的原阶段6。后4个匹配为0/4、0/4、1/4。重复效应与类别/原阶段定义强烈混杂，不能概括为重复操作必然丢失。',
'\n## 已有视觉/特征与分数记录能支持什么',
'只使用现有特征：为候选帧找同视频、相隔≥30秒且双方离GT原阶段边界≥5秒的最近邻。DINO有3783个有效有向帧对，同原阶段1708/3783；CLIP为1481/3783。随机时间合格对照同原阶段约10.23%，说明特征含阶段结构，不能说视觉代表性完全无效。',
'若限定两端均为目标类：DINO的跨目标类别近邻681/2359（28.87%），CLIP为877/2327（37.69%）。这是帧加权、有时间筛选和时长混杂、非独立的描述统计；不是分类错误率，也不是聚类实际合并率。按跨类最高相似度、每视频最多一对抽取的图例显示：术野相近，局部器械/内容存在差异。没有操作标注，不将GT差异直接等同操作差异。',
'取每视频变化量最高10%的帧对，落在GT原阶段边界±3秒的比例：像素MAE64/488=13.11%，DINO变化76/488=15.57%，CLIP变化61/488=12.50%；全部相邻帧对基线645/4880=13.22%。大变化对阶段边界的富集弱或无富集。边界不是有效操作标签，不能将所有阶段内部大变化判为无关。',
'视觉反例：视频288的472.40→473.40秒出现视野移开和明显模糊，仍在同一GT原阶段7；505.44→506.44秒也出现画面移开，仍为原阶段2。它们说明大变化可能来自非阶段转换，不证明其余变化无用。',
'FOCUS零选帧14个实例全部至少有已有评分（各2–16个候选），不能归因为这些实例从未被探索。保存分数的含义、排序及时间集中需要结合选帧规则；均值高不等于相对优先级高，不能写“低相关性导致漏选”。',
'缺项：KTV没有保存assignment/中心，不能证明重复阶段被同簇吞并；QCA没有完整逐帧多query相关性轨迹；MEDR没有完整事件成员/变化轨迹；没有人工器械交互、有效操作、镜头移动标注。像素质量统计对部分native/DAFS选帧使用最近1fps缓存帧，时间误差已保存；不能当作精确选中像素。',
'\n## 实现与公平性限制',
'KTV第一阶段使用DINO-small CLS而非官方large pooler，不含token pruning；MaxInfo Fast为当前参数适配，不声称官方默认算法；QCA为HF BLIP/预算适配；FOCUS为HF BLIP适配；MEDR是近似论文重实现，不是严格复现。DAFS候选池与共享1fps池不同。',
f"MaxInfo平均实际72帧，不能与平均122帧的uniform当作等预算比较。按每视频实际K配对10台（6份已有uniform_match、4台直接复用同K的uniform0.25），pooled Macro-F1：MaxInfo {pct(details['matched_k_maxinfo']['macro_f1'])}%、uniform {pct(details['matched_k_uniform']['macro_f1'])}%；MaxInfo逐视频8胜2负。仍存在native uniform与缓存候选池差异，不能宣称严格等候选池优势。不能把零散uniform_match记录拼接成新的完整fps曲线点。",
'32B当前模型文件有既有hash冻结记录，但上游revision未核实，record的model_revision为null；不能声称验证了指定上游commit。未补下载/修改模型。',
'\n## 对论文故事的实际含义',
'可以围绕“压缩时保留什么证据”组织第三章；首先呈现经过接口核对的四类压缩曲线、逐类/逐视频与实例诊断，再用视觉近邻、变化帧和方法互补案例检验候选解释。现有证据尚不足以断言视觉相似就不可替代、边界帧一定最有价值、或医学独有机制。',
'“可替代性/保留价值”应是待检验量，不是已证实属性。本轮没有删减/替换后的前向，因此不报告因果边际贡献。后续若开展受控前向，需独立保留版本并固定实际processor尺寸、预算、候选池及prompt；GT条件探针只能标为validation诊断，不能当作部署方法。',
'\n## 文件与复现',
'- `four_class_uniform_diagnostics.png/.pdf`：四类曲线六面板；`four_class_uniform_curve.csv`：原始数据。',
'- `uniform_processor_size_audit.csv`：30条真实尺寸/网格/token；`uniform_subgroup_sensitivity.json`、`uniform_leave_one_video_out.csv`：敏感性分析。',
'- `gt_instance_audit.csv`：594条实例，完整选中时间戳、候选数、边界前后最近证据、最佳同类预测/IoU、匹配及重叠错误flags。',
'- `method_video_audit.csv`：110条视频记录，实际K、token、空档、时间分布；`per_video_val_only.json`：逐视频主评测。',
'- `all_val10_aligned_timelines.png/.pdf`：全部val10的GT/三种探针预测/选帧对齐；`contact_sheets/`：失败、成功上下文及相似帧/变化帧。',
'- `source_records_val_only.json`：110份含完整prompt和解析前回答的已有记录；`uniform_interface_audits_val_only.json`：30份processor审计。',
'- `source_sha256.json`、`PROVENANCE.json`：源预测与GT/manifest/script哈希；`curve_analysis_details.json`：复用历史评测器重算全部11配置的Acc/Macro-F1/Edit/F1@10/25/50并逐项一致，及评测源hash。',
'- CPU脚本：`analyze_cpu.py`（上一级）、`curve_diagnostics.py`、`write_report.py`。原始主评测仍采用历史贪心segmental匹配；本轮重复诊断是同类一对一匹配，二者口径不同。边界按最近帧round，源GT inclusive end转换为end+1后左闭右开。',
'- 新分析远端目录：`@@CATAFRAME_RUNS_ROOT@@/cataframe-val10-evidence-analysis-20261212-r1`。控制端目录：`'+str(P)+'`。',
'首次CPU执行因external inspect.py遮蔽Python标准库失败；未修改该文件，改用Python -I成功。所有尝试日志保留。远端没有rsync，未改配置，改用明确文件清单scp取回。']
with (P/'REPORT.md').open('x') as f:f.write('\n\n'.join(text)+'\n')
# Readable new contact sheets; preserve prior images.
frames=pathlib.Path('@@CATAFRAME_EXTERNAL_ROOT@@/local-resource')
cases=json.loads((P/'feature_pair_visual_cases.json').read_text())
for enc in ['dino','clip']:
 rows=[x for x in cases if x['encoder']==enc]
 sheet=Image.new('RGB',(1000,len(rows)*280),'white');dr=ImageDraw.Draw(sheet)
 for n,x in enumerate(rows):
  y=n*280
  for col,key in enumerate(['frame_i','frame_j']):
   im=Image.open(frames/f"vid_{x['video_id']}"/f"{x[key]:04d}.jpg").convert('RGB');im=im.resize((256,192));sheet.paste(im,(col*500+20,y+44))
   t=x['time_i' if col==0 else 'time_j'];ph=x['phase_i' if col==0 else 'phase_j'];dr.text((col*500+20,y+12),f"Video {x['video_id']} | {t:.2f}s | original GT phase {ph}",fill='black')
  dr.text((20,y+246),f"{enc} cosine {x['similarity']:.4f}; different target GT classes; >=30s apart, >=5s from boundaries",fill='black')
 sheet.save(P/'contact_sheets'/f'{enc}_similar_pairs_readable.png')
print(P/'REPORT.md')
