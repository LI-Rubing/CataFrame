import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import pathlib,json,hashlib,collections
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
R=pathlib.Path(__file__).resolve().parent
rng=np.random.default_rng(20261213)
samples=json.loads((R/'manifests/single_frame_samples.json').read_text());context=json.loads((R/'manifests/context20.json').read_text())
results={p.stem:json.loads(p.read_text()) for p in (R/'results').glob('*.json')}
def parse_label(raw):
    try:
        value=json.loads(raw).get('label')
    except Exception:
        return None
    if type(value) is int and value in [1,2,3,4]:return value
    if value in ['1','2','3','4']:return int(value)
    if value in ['other','undecidable']:return value
    return None
rows=[]
for s in samples:
 p=results.get(s['id']);label=parse_label(p['raw_response']) if p else None
 rows.append(dict(**{k:v for k,v in s.items() if k!='image_path'},predicted_label=str(label),correct=bool(label==s['class_id']),undecidable=label=='undecidable',other=label=='other',parse_failure=p is not None and label is None,worker_parse_error=p is not None and p['parse_error'] is not None,numeric_string_reparse=bool(label is not None and p and p['parse_error'] is not None),inference_missing=p is None,output_truncated=bool(p and p['hit_max_new_tokens']),raw_response=p['raw_response'] if p else ''))
df=pd.DataFrame(rows);df.to_csv(R/'data/single_frame_predictions.csv',index=False)
for group,name in [(['video_id'],'video'),(['class_id'],'phase'),(['original_phase'],'original_phase'),(['video_id','instance','original_phase','class_id'],'instance'),(['video_id','class_id'],'video_phase')]:
 out=df.groupby(group).agg(n=('correct','size'),n_correct=('correct','sum'),accuracy=('correct','mean'),n_undecidable=('undecidable','sum'),n_other=('other','sum'),n_parse_failures=('parse_failure','sum'),n_worker_parse_errors=('worker_parse_error','sum'),n_numeric_string_reparsed=('numeric_string_reparse','sum'),n_missing=('inference_missing','sum'));out.to_csv(R/'data'/f'single_frame_by_{name}.csv')
pd.crosstab(df.class_id,df.predicted_label,dropna=False).to_csv(R/'data/single_frame_confusion.csv')
summary=[]
for phase,sub in [('all',df)]+[(str(c),ss) for c,ss in df.groupby('class_id')]:
 # Balanced instances within phase within video, video cluster CI.
 ins=sub.groupby(['video_id','class_id','instance']).correct.mean();vid=ins.groupby(level=[0,1]).mean().groupby(level=0).mean();vals=vid.values
 boot=rng.choice(vals,(2000,len(vals)),True).mean(1)
 summary.append(dict(phase=phase,n_frames=len(sub),n_instances=len(ins),n_videos=len(vid),correct=int(sub.correct.sum()),micro_accuracy=float(sub.correct.mean()),balanced_accuracy=vals.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),undecidable=int(sub.undecidable.sum()),other=int(sub.other.sum()),parse_failures=int(sub.parse_failure.sum()),worker_parse_errors=int(sub.worker_parse_error.sum()),numeric_string_reparsed=int(sub.numeric_string_reparse.sum()),missing=int(sub.inference_missing.sum())))
sumdf=pd.DataFrame(summary);sumdf.to_csv(R/'data/single_frame_summary_cluster_ci.csv',index=False)
paired=[]
for s in context:
 p=results.get(s['id']);c=results.get(s['center_id']);label=parse_label(p['raw_response']) if p else None;clabel=parse_label(c['raw_response']) if c else None
 paired.append(dict(id=s['id'],center_id=s['center_id'],video_id=s['video_id'],instance=s['instance'],class_id=s['class_id'],single_label=str(clabel),context_label=str(label),single_correct=clabel==s['class_id'],context_correct=label==s['class_id'],rescued=clabel!=s['class_id'] and label==s['class_id'],lost=clabel==s['class_id'] and label!=s['class_id'],context_undecidable=label=='undecidable',context_parse_failure=p is not None and label is None,worker_parse_error=p is not None and p['parse_error'] is not None,missing=p is None))
paired=pd.DataFrame(paired);paired.to_csv(R/'data/context20_paired.csv',index=False)
paired.groupby('video_id')[['single_correct','context_correct','rescued','lost','context_undecidable','context_parse_failure','missing']].sum().to_csv(R/'data/context20_by_video.csv')
viddelta=paired.assign(delta=paired.context_correct.astype(int)-paired.single_correct.astype(int)).groupby('video_id').delta.mean().values;boot=rng.choice(viddelta,(2000,len(viddelta)),True).mean(1)
contextsum=dict(n=len(paired),single_correct=int(paired.single_correct.sum()),context_correct=int(paired.context_correct.sum()),rescued=int(paired.rescued.sum()),lost=int(paired.lost.sum()),accuracy_delta=float(viddelta.mean()),delta_lo=float(np.quantile(boot,.025)),delta_hi=float(np.quantile(boot,.975)))
(R/'data/context20_summary.json').write_text(json.dumps(contextsum,indent=2))
# Stratified correct/error review, max two per video per correctness side; hidden sampled side.
review=[]
for (vid,correct),sub in df.groupby(['video_id','correct']):
 eligible=sub[~sub.inference_missing];k=min(2,len(eligible))
 for ix in rng.choice(eligible.index,k,False):review.append(dict(sample_id=df.loc[ix,'id'],video_id=int(vid),correct=bool(correct),population=len(eligible),inclusion_probability=k/len(eligible)))
rng.shuffle(review);out=R/'diagnostic_review_blind';out.mkdir(exist_ok=True)
lookup={s['id']:s for s in samples};blank=[]
for i,x in enumerate(review,1):
 bid=f'D{i:03d}';x['blind_id']=bid;s=lookup[x['sample_id']];im=Image.new('RGB',(256,216),'white');ImageDraw.Draw(im).text((5,3),bid,fill='black');im.paste(Image.open(s['image_path']).convert('RGB'),(0,24));im.save(out/f'{bid}.jpg')
 blank.append(dict(blind_id=bid,reviewer='',reviewer_qualification='',instrument_visibility='',visible_operation='',instrument_tissue_interaction='',occlusion='',blur='',view_quality='',coexisting_factors='',uncertain='',notes='',review_status='unreviewed'))
pd.DataFrame(blank).to_csv(out/'annotations.csv',index=False);(R/'private/diagnostic_review_key.json').write_text(json.dumps(review,indent=2))
(out/'index.html').write_text('<meta charset="utf-8"><h1>Single-frame blind review: unreviewed</h1><p>Stratified by video and correctness; all source labels/predictions hidden. Multi-label observations allowed. No clinical importance judgement requested.</p>'+''.join(f'<p>{x["blind_id"]}</p><img src="{x["blind_id"]}.jpg">' for x in blank))
fig,ax=plt.subplots(figsize=(6,4));sub=sumdf[sumdf.phase!='all'];ax.bar(sub.phase,sub.balanced_accuracy,yerr=[sub.balanced_accuracy-sub.lo,sub.hi-sub.balanced_accuracy],capsize=3);ax.set(xlabel='Frozen rel4 class',ylabel='Instance/phase/video balanced accuracy',ylim=(0,1));fig.tight_layout();fig.savefig(R/'figures/single_frame_accuracy.png',dpi=180);fig.savefig(R/'figures/single_frame_accuracy.pdf');plt.close(fig)
report='''\n\n## 4.4 固定32B诊断实测补充\n\n模型Qwen3-VL-32B-Instruct BF16，256×192 image输入，greedy；四类定义与E2一致，单帧中性prompt和所有原始回答、token输入、像素/文件hash保存在manifests与results。单帧不提供真实标签、时间、顺序或进度。报告以全部抽样帧为分母，other、不可判定、解析失败、推理缺失分开；正确率不命名为医学证据有效率。95%区间按视频聚类，样本仍仅val10。\n\n```\n'''+sumdf.to_string(index=False,float_format=lambda x:f'{x:.4f}')+'''\n```\n\n固定20个目标的同中心单帧/前中后三帧比较：\n\n```json\n'''+json.dumps(contextsum,indent=2)+'''\n```\n\n帧数变化是该配对诊断的明确干预，未与432帧主表混用。三图无时间戳/GT，每张保持256×192；结果只能说明该20个目标的上下文敏感性，不能独立解释E2整视频漏检因果。correct/error两侧按视频抽样的盲审图册见diagnostic_review_blind，隐藏键在private；未由真实审阅者完成标注。\n'''
(R/'DIAGNOSTIC_RESULTS.md').write_text(report)
base=(R/'RESULTS_DRAFT.md').read_text().split('## 4.4 固定32B阶段内可辨性（协议与执行）')[0];supplement=(R/'SUPPLEMENT.md').read_text() if (R/'SUPPLEMENT.md').exists() else '';(R/'RESULTS_DRAFT.md').write_text(base+report+supplement)
print('DIAGNOSTIC_REPORT',sumdf.to_string(index=False),contextsum,flush=True)
