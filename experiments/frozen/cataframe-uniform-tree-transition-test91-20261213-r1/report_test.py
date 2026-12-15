"""Post-hoc report, GT diagnostics and input audit; never a selector dependency."""
import pathlib,sys,json,csv,hashlib,collections,time
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R));from common import atomic_json,manifest,MAP,legacy_modules
methods=['uniform_common1fps','coverage_tree','transition_penalty','transition_retain','transition_both','boundary_tree'];labels=['Uniform','Original coverage Tree','Penalty only','Before/after only','Combined','Old visual preference']
e=sorted((R/'evaluations').glob('test_*/metrics.json'))[-1].parent;metrics=json.loads((e/'metrics.json').read_text());by={r['method']:r for r in metrics};per=json.loads((e/'per_video.json').read_text());pv={(r['method'],r['video_id']):r for r in per};inst=json.loads((e/'instances.json').read_text());sa=json.loads((R/'audit/SELECTION_AUDIT.json').read_text());diag=json.loads((R/'audit/NEW_SUMMARY.json').read_text());dg={x['method']:x for x in diag};fr=json.loads((R/'events/FREEZE.json').read_text());_,vm=manifest('test');vm={k:v for k,v in vm.items() if v.get('split')=='test'};checks=[];pred={};cost=[]
for f,h in fr['source_hashes'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
for f,h in fr['selection_hashes'].items():assert hashlib.sha256((R/'selections'/f).read_bytes()).hexdigest()==h,f
for m in methods:
 for vid,v in vm.items():
  pp=next((R/'results').glob(f'{m}__test__vid{vid}/attempt_*/prediction.json'));p=json.loads(pp.read_text());a=json.loads((pp.parent/'interface_audit.json').read_text());idx=p['sampling']['frame_indices'];ts=[i/v['fps'] for i in idx];u=json.loads(next((R/'results').glob(f'uniform_common1fps__test__vid{vid}/attempt_*/prediction.json')).read_text());c=dict(unique_exact_k=len(idx)==len(set(idx))==u['actual_k_used'],chronological=idx==sorted(idx),true_times=a['original_frame_timestamps_sec']==ts,pairs=a['temporal_pairs']==[idx[i:i+2] for i in range(0,len(idx),2)],video_hash=p['video_sha256']==v['sha256'],dtype=p['dtype']=='bfloat16',prompt=p['full_prompt']==legacy_modules()[0]['build_prompt'](v['duration_sec']),resolution=a['processor_resolution']==[256,192],grid=a['video_grid_thw']==[[len(idx)//2,12,16]],timestamp_tokens=a['actual_timestamp_tokens_sec']==[round((ts[i]+ts[i+1])/2,1) for i in range(0,len(ts),2)],no_gt=p['read_gt'] is False,do_resize=p['do_resize'] is False)
  if m.startswith('transition_'):
   sp=R/'selections'/f'{m}__test__vid{vid}.json';s=json.loads(sp.read_text());c.update(selected_frames=idx==s['frame_indices'],selection_hash=p['selection_sha256']==hashlib.sha256(sp.read_bytes()).hexdigest())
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
   p={};mapping='no verified worker identity'
   for ip in (R/'events').glob('CUDA_IDENTITY_gpu*.json'):
    ident=json.loads(ip.read_text());normalize_uuid=lambda u:str(u).lower().replace('gpu-','').replace('-','')
    live=next((w for w in z['processes'] if w['pid']==ident['pid']),None)
    if live and normalize_uuid(ident['cuda_device_zero_uuid'])==normalize_uuid(g['uuid']):p=live;mapping='same worker PID reports actual CUDA UUID matching physical NVML UUID';break
   if not p:
    p=next((w for w in z['processes'] if f"--gpu {g['index']} --split test" in w.get('argv','')), {})
    mapping='worker physical_gpu argument plus coordinator CUDA_VISIBLE_DEVICES; no independent kernel PID translation' if p else 'no verified worker identity'
   if not p:
    p=procs.get(int(c['pid']),{});mapping='observed Ngid correlation only (NUMA group, not a namespace PID)' if p else mapping
   resources.append(dict(snapshot=fp.name,physical_gpu=g['index'],uuid=g['uuid'],pci_bus=g['pci.bus_id'],total_mib=g['memory.total [MiB]'],used_mib=g['memory.used [MiB]'],utilization=g['utilization.gpu [%]'],nvml_pid=c['pid'],container_pid=p.get('pid'),argv=p.get('argv'),pid_mapping_evidence=mapping,observed_ngid=p.get('ngid'),classification='shepherd occupancy' if p.get('shepherd') else 'real inference' if ('inference_worker.py' in p.get('argv','') or 'launch_worker.py' in p.get('argv','')) else 'no compute/unknown'))
atomic_json(R/'reports/PHYSICAL_GPU_EVIDENCE.json',resources,exclusive=False)
with (R/'reports/physical_gpu_evidence.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=resources[0]);w.writeheader();w.writerows(resources)
assert len(vm)==91 and all(by[m]['completed']==by[m]['expected']==91 for m in methods)
assert len(checks)==546 and len(list((R/'jobs').glob('*__val__*.json')))==0
# All 91 timelines exported in one paginated standalone PDF; ten cases shown inline.
from matplotlib.backends.backend_pdf import PdfPages
gt=collections.defaultdict(list)
for a in csv.DictReader(open('@@CATAFRAME_ANNOTATIONS@@')):gt[int(a['video_id'])].append((int(a['start_frame'])/25,(int(a['end_frame'])+1)/25,MAP.get(int(a['phase_id']),0)))
colors=['#ddd','#4e79a7','#f28e2b','#59a14f','#e15759'];vids=sorted(vm)
def timelines(ids):
 fig,axes=plt.subplots(len(ids),1,figsize=(16,2.7*len(ids)),layout='constrained');axes=np.atleast_1d(axes)
 for ax,vid in zip(axes,ids):
  for j,m in enumerate(methods[:5]):
   p=pred[m,vid]
   for s in p['segments']:ax.broken_barh([(s['start_sec'],s['end_sec']-s['start_sec'])],(j-.27,.54),facecolors=colors[int(s['phase_id'])],edgecolors='white')
   ax.vlines(p['sampling']['frame_timestamps_sec'],j-.4,j-.32,linewidth=.35,color='black')
  for a,b,c in gt[vid]:ax.broken_barh([(a,b-a)],(4.73,.54),facecolors=colors[c],edgecolors='white')
  ax.set_yticks(range(6),labels[:5]+['GT offline']);ax.set_xlim(0,vm[vid]['duration_sec']);ax.set_title(f'vid{vid}, actual K={pred[methods[0],vid]["actual_k_used"]}, combined vs original Tree F1@25 {100*(pv["transition_both",vid]["F1@25"]-pv["coverage_tree",vid]["F1@25"]):+.2f}pp');ax.set_xlabel('True source time (s)');ax.grid(axis='x',alpha=.15)
 return fig
with PdfPages(R/'reports/test91_all_timelines.pdf') as pdf:
 for start in range(0,91,8):
  fig=timelines(vids[start:start+8]);pdf.savefig(fig);plt.close(fig)
delta={v:pv['transition_both',v]['F1@25']-pv['coverage_tree',v]['F1@25'] for v in vids}
rank=sorted(vids,key=lambda v:(delta[v],v));cases=list(dict.fromkeys(rank[:5]+rank[-5:]));fig=timelines(cases);fig.savefig(R/'reports/test91_gain_loss_timelines.png',dpi=120);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
for i,m in enumerate(methods[:5]):
 x=by[m];axes[0].plot(range(6),[100*x[k] for k in ['accuracy','macro_f1','edit','F1@10','F1@25','F1@50']],marker='o',label=labels[i]);axes[1].bar(i,x['matched_instances'])
axes[0].set_xticks(range(6),['Acc','Macro-F1','Edit','F1@10','F1@25','F1@50']);axes[0].set_ylabel('%');axes[0].legend(fontsize=7);axes[0].grid(alpha=.2);axes[1].set_xticks(range(5),labels[:5],rotation=20,ha='right',fontsize=8);axes[1].set_ylabel('IoU25 matched instances');fig.suptitle('test91: frozen parameters, identical per-video actual unique K');fig.savefig(R/'reports/test91_overview.png',dpi=170);plt.close(fig)
# Input-frame comparisons for numerically selected gain/loss videos, GT used only here.
from PIL import Image,ImageDraw
from common import load_functions
import cv2
cv2.setNumThreads(2);decode=load_functions(R/'vendor/decode_source.py');decode['cv2']=cv2
caseids=list(dict.fromkeys(rank[:2]+rank[-2:]));sheet=Image.new('RGB',(6*256,len(caseids)*240),'white');draw=ImageDraw.Draw(sheet);caseinfo=[]
for row,vid in enumerate(caseids):
 # Inspect midpoint of a missed target instance (or first annotation) as a diagnostic.
 own=[x for x in inst if x['method']=='transition_both' and x['video_id']==vid];miss=[x for x in own if not x['match_iou25']];target=max(miss or own,key=lambda x:x['duration_sec']);t=target['start_sec'];sample=[]
 for m in ['coverage_tree','transition_both']:
  idx=pred[m,vid]['sampling']['frame_indices'];native=sorted(idx,key=lambda i:(abs(i/vm[vid]['fps']-t),i))[:3];sample.extend((m,i) for i in sorted(native))
 wanted=sorted(set(i for m,i in sample));
 # decoder's even-count rule needs an extra source frame if all six have odd unique count.
 if len(wanted)%2:
  extra=next(i for i in range(int(vm[vid]['n_frames'])) if i not in wanted);wanted=sorted(wanted+[extra])
 imgs,info=decode['decode_specific_frames'](vm[vid]['video_path'],wanted,max_pixels=50176);bank=dict(zip(info['frame_indices'],imgs));y=row*240;draw.text((4,y+2),f'vid{vid}: combined-original F1@25 {delta[vid]*100:+.2f}pp; offline GT instance start={t:.2f}s',fill='black')
 for col,(m,i) in enumerate(sample):sheet.paste(Image.fromarray(bank[i]).resize((256,192)),(col*256,y+24));draw.text((col*256+3,y+219),f'{m} {i/vm[vid]["fps"]:.2f}s',fill='black')
 caseinfo.append(dict(video_id=vid,F1_25_delta=delta[vid],offline_target_instance=target,frames=[dict(method=m,source_frame=i,time_sec=i/vm[vid]['fps']) for m,i in sample]))
sheet.save(R/'reports/test91_selected_frame_comparisons.jpg',quality=92);atomic_json(R/'reports/CASE_PROVENANCE.json',dict(selection='Two largest losses and gains by combined-minus-original F1@25; GT only posthoc',cases=caseinfo),exclusive=False)
# Summary tables and complete per-video CSVs.
main=[]
for m in methods:
 x=dict(by[m]);x.pop('primary_aggregate',None);main.append(x)
atomic_json(R/'reports/main.json',main,exclusive=False)
keys=['method','completed','mean_k','accuracy','macro_f1','edit','F1@10','F1@25','F1@50','matched_instances','gt_instances','mean_gen_sec','peak_gib']
with (R/'reports/main.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(main)
with (R/'reports/per_video_six_metrics.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=per[0]);w.writeheader();w.writerows(per)
newcount=sum(not x['reused'] for x in cost if x['method'].startswith('transition_'));newreused=273-newcount
lines=['# 转换感知 Uniform＋Tree：直接 test91 比较','','按用户“不要再跑val，就用test去看”的明确指示执行。本次没有新增val选择、推理或评价；旧val门槛被用户覆盖，原记录保留。全部四组固定参数运行test91，没有按test结果改参数或选版本。','','| 方法 | N | 平均唯一K | Acc | Macro-F1 | Edit | F1@10 | F1@25 | F1@50 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for m,l in zip(methods,labels):lines.append(f'| {l} | 91 | {by[m]["mean_k"]:.2f} | '+' | '.join(f'{100*by[m][k]:.2f}' for k in ['accuracy','macro_f1','edit','F1@10','F1@25','F1@50'])+' |')
lines+=['','主四组是原coverage Tree、仅转换合并惩罚、仅前后保留、组合；Uniform和旧视觉偏好版为额外历史参照。不使用综合分排名。测试集以前已有暴露，本轮为冻结版本的探索性比较。','','## 输入、资源与复用','','32B BF16、原rel4 v2 prompt、256×192、greedy max4096、共同候选池、原Uniform保护骨架以及逐视频实际唯一K全部固定。546/546份实际输入审计通过，273份新选择冻结哈希通过。GT只用于本报告之后的离线诊断，预测读取只用于相同输入复用核查。','','无test JPEG缓存，清晰度按原导出图JPEG80/4:2:0格式从同一源帧内存重建；未改变模型实际输入的源视频解码，不新增候选帧或模型调用。',f'三组新臂共273份输出，其中实际新增推理{newcount}份、完全相同输入复用{newreused}份；另复用273份历史参照输出。所有GPU作业通过8h20-3原shepherd run机制，等待VideoSum test和PRISM test既有队列完成后运行，不停止其他任务。逐卡UUID、显存、利用率、NVML PID、worker PID/命令及关联依据见physical_gpu_evidence.csv；优先用同一worker自行报告的CUDA UUID关联物理NVML UUID；记录关联依据。Ngid只是NUMA group，不能当作稳定PID命名空间映射。','','## 跨边界、实例漏检与碎片','','| 方法 | 跨GT边界合并 | 最终跨界节点 | 边界前最近帧 s | 边界后最近帧 s | IoU25匹配 | 碎片实例 |','|---|---:|---:|---:|---:|---:|---:|']
for m,l in zip(methods,labels):
 x=dg[m];lines.append(f'| {l} | '+(f"{x['merge_crossings']}/{x['merges']} | {x['cut_crossings']}/{x['cuts']}" if m!='uniform_common1fps' else 'N/A | N/A')+f" | {x['mean_before_sec']:.2f} | {x['mean_after_sec']:.2f} | {by[m]['matched_instances']}/{by[m]['gt_instances']} | {x['fragmented_instances']} |")
lines+=['','GT边界按相邻原注释的映射类别变化，包含0↔目标；6/9映射成同一类，原类别跨界逐节点另存。节点包络可包含独立Uniform保护锚点，跨界并不自动代表选帧错误。碎片为一个GT实例内存在>1段相交的同类预测。','','| 方法 | 同向类别边界匹配/GT边界 | 匹配边界MAE s | IoU25已匹配实例端点MAE s |','|---|---:|---:|---:|']
for m,l in zip(methods,labels):
 x=dg[m];errs=[abs(y[k]) for y in err if y['method']==m for k in ['start_error_sec','end_error_sec']];lines.append(f"| {l} | {x['matched_boundaries']}/{x['gt_boundaries']} | {x['boundary_mae_sec']:.2f} | {np.mean(errs):.2f} |")
lines+=['','边界匹配采用一对一同方向类别转换，未匹配分母保留；条件MAE不能单独作为优劣结论。逐边前后距离、逐实例起止误差、漏检和碎片均提供JSON明细。','','## 成本','','| 方法 | generation s/视频 | total job s/视频 | 当前cached选择 s/视频 | peak GiB |','|---|---:|---:|---:|---:|']
for m,l in zip(methods,labels):
 c=[x for x in cost if x['method']==m];sel=[x['selection_sec'] for x in sa if x['method']==m];lines.append(f"| {l} | {np.mean([x['generation_sec'] for x in c]):.2f} | {np.mean([x['job_sec'] for x in c]):.2f} | {np.mean(sel) if sel else 0:.3f} | {max(x['peak_gib'] for x in c):.2f} |")
lines+=['','复用行当前选择成本记0，不表示历史算法免费。generate计时包含模型prefill与输出decode；模型加载在worker日志，未混入逐job计时。清晰度所需源视频解码包含在本轮选择成本。DINO冷特征提取成本未知，无端到端加速声明。逐视频input/visual tokens、源视频decode、processor、generate、job时间见cost_per_video.csv。','','## 逐例对照与文件','','- `test91_all_timelines.pdf`：全部91视频，四组方法加Uniform、离线GT和实际选帧ticks。','- `test91_gain_loss_timelines.png`：按组合相对原Tree F1@25差值抽取五个最大收益和五个最大损失。','- `test91_selected_frame_comparisons.jpg`及CASE_PROVENANCE.json：两个最大收益、两个最大损失的实际输入帧对照，针对事后GT实例起点；不参与选择。','- `per_video_six_metrics.csv`、`paired_vs_original_tree.json`：全部逐例六指标与配对差。','- `audit/new_instance_diagnostics.json`、`new_boundary_sides.json`、`new_merge_crossings.json`：实例、边界、逐合并审计。','- `events/FREEZE.json`、METHOD_SPEC.md、selector_test.py、transition_signal.py：源码参数和冻结哈希。','','持续变化信号与旧单帧视觉差异不同，但仍不是语义阶段边界检测器；持续失焦/遮挡可能误触发，清晰度只是相对锐度，不能证明手术语义。保留所有旧结果；没有push、删除或Overleaf改动。']
(R/'reports/REPORT.md').write_text('\n'.join(lines)+'\n')
atomic_json(R/'events/TEST_REPORT_COMPLETE.json',dict(time=time.time(),test_videos=91,factorial_arms=4,new_arm_outputs=273,actual_new=newcount,exact_input_reused=newreused,historical_reused=273,actual_input_audit_pass=True,no_val_jobs=True),exclusive=False)
atomic_json(R/'TRACKER.json',dict(state='complete_test91',new_arm_outputs=273,actual_new=newcount,reused=newreused+273,no_new_val=True,report='reports/REPORT.md'),exclusive=False);print('TEST91_REPORT_COMPLETE',flush=True)
for m in methods:print(json.dumps({k:by[m][k] for k in keys if k in by[m]}),flush=True)
