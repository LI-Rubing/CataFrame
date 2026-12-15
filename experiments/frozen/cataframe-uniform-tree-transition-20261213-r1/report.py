"""Post-hoc report, GT diagnostics and input audit; never a selector dependency."""
import pathlib,sys,json,csv,hashlib,collections,time
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R));from common import atomic_json,manifest,MAP,legacy_modules
methods=['uniform_common1fps','coverage_tree','transition_penalty','transition_retain','transition_both','boundary_tree'];labels=['Uniform','Original coverage Tree','Penalty only','Before/after only','Combined','Old visual preference']
e=sorted((R/'evaluations').glob('val_*/metrics.json'))[-1].parent;metrics=json.loads((e/'metrics.json').read_text());by={r['method']:r for r in metrics};per=json.loads((e/'per_video.json').read_text());pv={(r['method'],r['video_id']):r for r in per};inst=json.loads((e/'instances.json').read_text());sa=json.loads((R/'audit/SELECTION_AUDIT.json').read_text());diag=json.loads((R/'audit/NEW_SUMMARY.json').read_text());dg={x['method']:x for x in diag};fr=json.loads((R/'events/FREEZE.json').read_text());_,vm=manifest('val');checks=[];pred={};cost=[]
for f,h in fr['source_hashes'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
for f,h in fr['selection_hashes'].items():assert hashlib.sha256((R/'selections'/f).read_bytes()).hexdigest()==h,f
for m in methods:
 for vid,v in vm.items():
  pp=next((R/'results').glob(f'{m}__val__vid{vid}/attempt_*/prediction.json'));p=json.loads(pp.read_text());a=json.loads((pp.parent/'interface_audit.json').read_text());idx=p['sampling']['frame_indices'];ts=[i/v['fps'] for i in idx];u=json.loads(next((R/'results').glob(f'uniform_common1fps__val__vid{vid}/attempt_*/prediction.json')).read_text());c=dict(unique_exact_k=len(idx)==len(set(idx))==u['actual_k_used'],chronological=idx==sorted(idx),true_times=a['original_frame_timestamps_sec']==ts,pairs=a['temporal_pairs']==[idx[i:i+2] for i in range(0,len(idx),2)],video_hash=p['video_sha256']==v['sha256'],dtype=p['dtype']=='bfloat16',prompt=p['full_prompt']==legacy_modules()[0]['build_prompt'](v['duration_sec']),resolution=a['processor_resolution']==[256,192],grid=a['video_grid_thw']==[[len(idx)//2,12,16]],timestamp_tokens=a['actual_timestamp_tokens_sec']==[round((ts[i]+ts[i+1])/2,1) for i in range(0,len(ts),2)],no_gt=p['read_gt'] is False,do_resize=p['do_resize'] is False)
  if m.startswith('transition_'):
   sp=R/'selections'/f'{m}__val__vid{vid}.json';s=json.loads(sp.read_text());c.update(selected_frames=idx==s['frame_indices'],selection_hash=p['selection_sha256']==hashlib.sha256(sp.read_bytes()).hexdigest())
  assert all(c.values()),(m,vid,c);checks.append(dict(method=m,video_id=vid,checks=c));pred[m,vid]=p
  cost.append(dict(method=m,video_id=vid,actual_k=len(idx),visual_tokens=len(idx)//2*48,input_tokens=p['input_tokens'],decode_sec=p['decode_sec'],processor_sec=p['processor_sec'],generation_sec=p['gen_sec'],job_sec=p['total_sec'],peak_gib=p['peak_allocated_gib'],reused=m in ['uniform_common1fps','coverage_tree','boundary_tree'] or 'reuse_source' in p,physical_gpu=p.get('physical_gpu'),pid=p.get('worker_pid')))
atomic_json(R/'audit/ACTUAL_INPUT_AUDIT.json',dict(all_pass=True,rows=checks),exclusive=False)
# Boundaries of successfully IoU25-matched instances: errors are conditional, misses explicit.
err=[]
for a in inst:
 if a['match_iou25']:err.append(dict(method=a['method'],video_id=a['video_id'],instance=a['gt_instance'],start_error_sec=a['pred_start']-a['start_sec'],end_error_sec=a['pred_end']-a['end_sec']))
atomic_json(R/'audit/MATCHED_INSTANCE_BOUNDARY_ERRORS.json',err,exclusive=False)
with (R/'reports/cost_per_video.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=cost[0]);w.writeheader();w.writerows(cost)
# Factorial per-video deltas, including interaction.
paired=[]
for vid in sorted(vm):
 for m in methods[2:5]:
  a,b=pv[m,vid],pv['coverage_tree',vid];z=dict(video_id=vid,method=m)
  for k in ['accuracy_known_timeline','macro_f1_4','edit','F1@10','F1@25','F1@50']:z[k+'_delta']=a[k]-b[k]
  paired.append(z)
atomic_json(R/'reports/paired_vs_original_tree.json',paired,exclusive=False)
# Physical ownership from compute UUID/PID, not mere device-file handles (CUDA opens all devices).
resources=[]
for fp in sorted((R/'audit').glob('resources_*.json')):
 z=json.loads(fp.read_text());gs=list(csv.DictReader(z['gpu'].splitlines(),skipinitialspace=True));cs=list(csv.DictReader(z['compute'].splitlines(),skipinitialspace=True));procs={p['ngid']:p for p in z['processes'] if p.get('ngid')}
 for g in gs:
  for c in cs:
   if c['gpu_uuid']!=g['uuid']:continue
   p=procs.get(int(c['pid']),{});mapping='observed Ngid correlation (NUMA group, not a namespace PID)' if p else 'worker physical_gpu argument plus coordinator CUDA_VISIBLE_DEVICES; no independent kernel PID translation'
   if not p:p=next((w for w in z['processes'] if f"--gpu {g['index']} --split val" in w.get('argv','')), {})
   resources.append(dict(snapshot=fp.name,physical_gpu=g['index'],uuid=g['uuid'],pci_bus=g['pci.bus_id'],total_mib=g['memory.total [MiB]'],used_mib=g['memory.used [MiB]'],utilization=g['utilization.gpu [%]'],nvml_pid=c['pid'],container_pid=p.get('pid'),argv=p.get('argv'),pid_mapping_evidence=mapping,observed_ngid=p.get('ngid'),classification='shepherd occupancy' if p.get('shepherd') else 'real inference' if 'inference_worker.py' in p.get('argv','') else 'no compute/unknown'))
atomic_json(R/'reports/PHYSICAL_GPU_EVIDENCE.json',resources,exclusive=False)
with (R/'reports/physical_gpu_evidence.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=resources[0]);w.writeheader();w.writerows(resources)
# Complete per-video timelines, plus actual selected source-frame ticks.
gt=collections.defaultdict(list)
for a in csv.DictReader(open('@@CATAFRAME_ANNOTATIONS@@')):gt[int(a['video_id'])].append((int(a['start_frame'])/25,(int(a['end_frame'])+1)/25,MAP.get(int(a['phase_id']),0)))
colors=['#ddd','#4e79a7','#f28e2b','#59a14f','#e15759']
fig,axes=plt.subplots(10,1,figsize=(16,30),layout='constrained')
for ax,vid in zip(axes,sorted(vm)):
 for j,m in enumerate(methods[:5]):
  p=pred[m,vid]
  for s in p['segments']:ax.broken_barh([(s['start_sec'],s['end_sec']-s['start_sec'])],(j-.27,.54),facecolors=colors[int(s['phase_id'])],edgecolors='white')
  ax.vlines(p['sampling']['frame_timestamps_sec'],j-.4,j-.32,linewidth=.35,color='black')
 for a,b,c in gt[vid]:ax.broken_barh([(a,b-a)],(4.73,.54),facecolors=colors[c],edgecolors='white')
 ax.set_yticks(range(6),labels[:5]+['GT (offline only)']);ax.set_xlim(0,vm[vid]['duration_sec']);ax.set_title(f'vid{vid} actual K={pred[methods[0],vid]["actual_k_used"]}; combined vs original Tree F1@25 delta {100*(pv["transition_both",vid]["F1@25"]-pv["coverage_tree",vid]["F1@25"]):+.2f} pp');ax.set_xlabel('Real source time (s)');ax.grid(axis='x',alpha=.15)
fig.savefig(R/'reports/all10_timelines.png',dpi=125);plt.close(fig)
# A compact overall chart, no aggregate ranking.
fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
for i,m in enumerate(methods[:5]):
 r=by[m];axes[0].plot(range(6),[100*r[k] for k in ['accuracy','macro_f1','edit','F1@10','F1@25','F1@50']],marker='o',label=labels[i]);axes[1].bar(i,r['matched_instances'])
axes[0].set_xticks(range(6),['Acc','Macro-F1','Edit','F1@10','F1@25','F1@50']);axes[0].set_ylabel('%');axes[0].legend(fontsize=7);axes[0].grid(alpha=.2);axes[1].set_xticks(range(5),labels[:5],rotation=20,ha='right',fontsize=8);axes[1].set_ylim(0,54);axes[1].set_ylabel('IoU25 matched instances /54');fig.savefig(R/'reports/val10_overview.png',dpi=170);plt.close(fig)
a,b=by['transition_both'],by['coverage_tree'];passed=a['F1@25']>b['F1@25'] and a['F1@50']>=b['F1@50'] and a['macro_f1']>=b['macro_f1'] and (a['accuracy']>b['accuracy'] or a['edit']>b['edit']);atomic_json(R/'events/VAL_DECISION.json',dict(time=time.time(),configuration_frozen=True,accept=passed,test_started=False,test_jobs=0,reason='Combined fails preregistered val gate; no further version/parameter tuning in r1'),exclusive=False)
lines=['# 转换感知 Uniform＋Tree v4 r1：val10 完整报告','','**结论：三组转换干预均未超过原 coverage Tree；组合未通过预先冻结门槛，不进入 test91。** 30/30 新推理成功，30 份有效历史结果复用。固定十视频、逐视频实际唯一 K、32B BF16、原 prompt/256×192/greedy4096/候选池。所有GPU工作仅在 HAPI→designated-gpu-node 正式 shepherd task mode 内完成。','','| 方法 | Acc | Macro-F1 | Edit | F1@10 | F1@25 | F1@50 |','|---|---:|---:|---:|---:|---:|---:|']
for m,l in zip(methods,labels):lines.append('| '+l+' | '+' | '.join(f'{100*by[m][k]:.2f}' for k in ['accuracy','macro_f1','edit','F1@10','F1@25','F1@50'])+' |')
lines+=['','四组为原 coverage Tree、仅惩罚、仅前后保留、组合；Uniform 和旧视觉偏好版仅作额外历史参照。宏平均/池化按旧评估协议不变；不使用综合分排名。每组10/10，平均K=121.8，总1218帧，逐视频相同；没有增加输入。','','## 资源与队列证据','','正式文档：`@@CATAFRAME_EXTERNAL_ROOT@@/local-resource`。读取后只用原入口，没有编辑基础设施。启动前八卡各143771MiB总显存、123264MiB已用，NVML PID316534。`/proc/989027/status` 的 Ngid316534 和精确 argv 证明它是 shepherd，占卡合成计算并非PRISM。完整UUID/PCI/显存/利用率/双PID/命令见 `physical_gpu_evidence.csv`。CUDA进程打开全部设备文件不能证明占用全部卡；NVML给出逐卡UUID与compute PID；容器worker归属由coordinator的CUDA_VISIBLE_DEVICES与--gpu参数及结果日志佐证。Ngid是NUMA group ID，不能当作稳定的PID命名空间映射：运行快照GPU0/2的Ngid与NVML PID不一致，这两卡不声称独立核实了内核PID转换；保留原始快照和对应证据来源。','','正式让卡日志证明八卡启动前均低于1GiB；八个32B worker在物理0–7各一份。结束恢复PID1009213，八卡各123264MiB；`logs/shepherd_run.log` 保留完整释放/恢复证据。没有停止其他实验，未下载新模型。','','队列核查：PRISM官方val10 pending0、PRISM旧适配pending0；启动前VideoSum未在远端生成队列。旧EFS101个未完成job和E3-pairs20个旧job仍在，但当时没有对应GPU进程，未擅自恢复。通过HAPI消息通知PRISM/VideoSum负责人启动窗口和结束交还；未收到显式回复，不声称有对方确认。','','## 旧结果审计与新版机制','','旧偏好版只按单帧对内部视觉差异奖励代表帧，没有持续性。新版用前后3帧局部稳定性和跨窗Q25分离，减去2倍窗内变化；至少2区域，取最高4区域均值。缓存十视频[N,16,16,384]有效，正确4×4池化。初审高信号最多42.9%受一格整体平移影响，因此在缓存网格上做保守平移残差检查，仅降低信号。详见 METHOD_SPEC.md、transition_signal.py。','','惩罚=.25×合并节点叶数×连接处持续变化；保留组锁定疑似转换前后6秒内各一对实际最清晰候选帧，最高floor(F/4)事件，最多F/2锁定帧对。所有组保留原Uniform骨架和完整同一候选集合；严格真实时间、帧对顺序、exact K。138项穷举/heap及持续阶跃/瞬时闪变检查通过；lambda0无锁结果与旧coverage Tree逐叶一致。代码、参数、选择哈希在任何新推理前冻结。','','| 方法 | 跨GT边界合并 /1196 | 最终跨界节点 /296 | 边界前距离 s | 边界后距离 s | IoU25漏检 /54 | 碎片实例 |','|---|---:|---:|---:|---:|---:|---:|']
for m,l in zip(methods,labels):
 x=dg[m];lines.append(f"| {l} | {x['merge_crossings'] if m!='uniform_common1fps' else 'N/A'} | {x['cut_crossings'] if m!='uniform_common1fps' else 'N/A'} | {x['mean_before_sec']:.2f} | {x['mean_after_sec']:.2f} | {x['missed_instances']} | {x['fragmented_instances']} |")
lines+=['','合并频率：旧coverage128/1196=10.70%，旧偏好127/1196=10.62%；组合仍128/1196。最终节点分母是所有视频296个灵活节点。统计基于节点真实时间包络，包络内可含独立保护的Uniform锚点；跨界不是错误标签。GT仅事后审计，全部108?端点不是此表分母：此表按88个相邻原注释的映射变化点计算，包含0↔目标变化，原6/9边界另存原始逐行数据。边界前/后分别取最近严格前帧/不早于边界帧，不能与旧报告的最近端点距离混用。','','| 方法 | 同方向类别边界匹配 /88 | 匹配边界MAE s | IoU25已匹配实例端点MAE s |','|---|---:|---:|---:|']
for m,l in zip(methods,labels):
 x=dg[m];es=[abs(y[k]) for y in err if y['method']==m for k in ['start_error_sec','end_error_sec']];lines.append(f"| {l} | {x['matched_boundaries']}/88 | {x['boundary_mae_sec']:.2f} | {np.mean(es):.2f} |")
lines+=['','同方向边界采用一对一最小时间差匹配；大量GT含0的转换没有对应预测，所以条件MAE不能独立比较优劣。`new_boundary_sides.json`保留每边最近证据、未匹配；`MATCHED_INSTANCE_BOUNDARY_ERRORS.json`保留已匹配实例有符号起止误差。IoU25漏检采用原评估器同类一对一匹配；碎片定义为同一GT实例内出现>1段相交同类预测，不与总预测段数混淆。','','## 成本','','| 方法 | generation s/视频 | total job s/视频 | cached selection s/视频 | peak GiB |','|---|---:|---:|---:|---:|']
for m,l in zip(methods,labels):
 cs=[x for x in cost if x['method']==m];sels=[x['selection_sec'] for x in sa if x['method']==m];lines.append(f"| {l} | {np.mean([x['generation_sec'] for x in cs]):.2f} | {np.mean([x['job_sec'] for x in cs]):.2f} | {np.mean(sels) if sels else 0:.3f} | {max(x['peak_gib'] for x in cs):.2f} |")
launch=json.loads((R/'events/LAUNCH.json').read_text());done=json.loads((R/'events/ALL_COMPLETE.json').read_text());lines += ['',f"30条新作业从wrapper启动到评价完成墙钟{done['time']-launch['time']:.1f}s，八卡worker计时见events/logs（不把墙钟×8当成精确GPU计费）。cached selection为当前执行成本，复用行记0不表示旧算法免费；旧coverage/偏好版原报告均约0.29s/视频。缓存DINO读取、信号计算、清晰度和树选择包含在cached selection计时内；旧结果推理时间来自历史批次，非本轮重复测量。generate计时含prefill和输出decode，未独立测prefill；模型加载计入wrapper墙钟、不计入job。特征冷提取成本未知，无端到端加速声明。input/visual tokens、decode/processor/generation每视频明细见cost_per_video.csv；不同时间token可导致总input tokens略异，视觉token和K严格固定。",'', '## 逐例视觉审计与失败机制','','`visual_nuisance_controls.jpg`、`proposed_event_windows.jpg`来自实际候选JPEG。按预定视觉代理排名抽取，标签只是审阅类别，不是真实阶段标签。逐帧目视检查：','','- vid810约189.4s、292.7s：器械退出视野前后，瞳孔附近局部内容改变；vid883约213s也有器械退出。这些是可见局部操作变化候选，不能据此断言阶段切换。','- vid288约360.3s出现短暂强光/视野偏移；持续分数0。vid295约74.2s短暂严重模糊，随后视野恢复，持续分数0。','- vid288约138.1s、481.4s视野整体偏移，平移相似度增益约.118/.102；后者持续分数被降至0。','- 高分反例：vid847约110.4s从清晰眼部视野变为持续大面积失焦/遮挡；vid288约506.4s切到偏离操作区的视野也得高分。这说明短窗稳定不等于清晰或手术转换。','- 清晰度选择只是在候选短窗内择相对较清晰的实际帧，没有保证两侧存在足够可用画面；因此锁定前后帧仍会耗掉有效灵活预算。','','所有十视频的GT/预测/实际帧ticks见all10_timelines.png；paired_vs_original_tree.json逐例六指标差值，new_instance_diagnostics.json逐实例漏检/碎片，trees/逐合并记录。','','## 冻结结论','','组合Acc53.49/Macro-F147.49/F1@2554.74/F1@5037.89，均低于原coverage57.85/52.39/62.00/42.00；未通过预先冻结gate。保留本版方法、完整结果与失败诊断，不进行追加调参或test91。GT、下游预测均不参与选帧；旧预测读取仅用于严格相同输入的复用核查。未删除、未push、未改Overleaf。']
# Remove an editorial placeholder, retain exact denominator.
lines=[x.replace('全部108?端点不是此表分母：','') for x in lines]
(R/'reports/REPORT.md').write_text('\n'.join(lines)+'\n');atomic_json(R/'TRACKER.json',dict(state='complete_val_rejected',new=30,reused=30,test_started=False,report='reports/REPORT.md'),exclusive=False);print('REPORT_COMPLETE',passed)
