"""Reproducible, CPU-only E2 diagnostics and figures; no model loading."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,csv,pathlib,statistics,collections,hashlib,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
R=pathlib.Path(__file__).resolve().parent
E=R/'evaluations/1797121554412480439'
O=R/'reports'/f'E2_{time.time_ns()}'
O.mkdir(parents=True,exist_ok=False)
def load(p): return json.loads(p.read_text())
def save(n,x): (O/n).write_text(json.dumps(x,indent=2,ensure_ascii=False))
def csvout(n,rows):
    with (O/n).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})
M=load(E/'metrics.json');P=load(E/'per_video.json');I=load(E/'instances.json')
V={v['video_id']:v for v in load(R/'manifests/val10_manifest.json')['videos']}
methods=['nested_uniform_0p0625fps','nested_uniform_0p125fps','nested_uniform_0p25fps','nested_uniform_1p0fps']
labels=['1/16 fps','1/8 fps','1/4 fps','1 fps']
C=['#b5b5b5','#4477AA','#EEAA33','#228833','#CC6677']
G=load(R/'audit/gt_target_instances.json')
raw={r['job_id']:load(pathlib.Path(r['source'])) for r in P}
dur=[x['duration_sec'] for x in G['288']]
all_dur=[x['duration_sec'] for g in G.values() for x in g]
q1,q2=np.quantile(all_dur,[1/3,2/3]).tolist()
for a in I:
    rec=raw[a['job_id']];t=sorted(set(rec['sampling']['frame_timestamps_sec']))
    dense=load(R/'manifests'/f'E2__nested_uniform_1p0fps__vid{a["video_id"]}.json')
    ct=[i/V[a['video_id']]['fps'] for i in dense['frame_indices']]
    s,e=a['start_sec'],a['end_sec'];picked=a['selected_timestamps']
    a['candidate_unique_frames']=sum(s<=x<e for x in ct)
    a['duration_tertile']='short' if a['duration_sec']<=q1 else 'medium' if a['duration_sec']<=q2 else 'long'
    a['repeat_type']='same_original_phase_repeat' if a['repeated_original_phase'] else 'merged_label_repeat' if a['repeated_rel4'] else 'first'
    for key,b in [('start',s),('end',e)]:
        before=[b-x for x in t if x<b];after=[x-b for x in t if x>=b]
        a[key+'_nearest_before_sec']=min(before) if before else None
        a[key+'_nearest_at_or_after_sec']=min(after) if after else None
    a['selected_first_sec']=min(picked) if picked else None
    a['selected_last_sec']=max(picked) if picked else None
    a['max_gap_including_instance_edges_sec']=max(np.diff([s,*picked,e]).tolist())
    # Focus-instance-specific spanning flag, not merely another instance of this class.
    gs=G[str(a['video_id'])];focus=a['target_instance']
    a['focus_spanned_with_other_gt']=any(z['phase_id']==a['class_id'] and
        max(0,min(z['end_sec'],e)-max(z['start_sec'],s))/(e-s)>=.25 and
        any(h['target_instance']!=focus and h['class_id']==a['class_id'] and
            max(0,min(z['end_sec'],h['end_sec'])-max(z['start_sec'],h['start_sec']))/h['duration_sec']>=.25 for h in gs)
        for z in rec['segments'])
    a['predicted_overlaps']=[dict(class_id=z['phase_id'],start_sec=z['start_sec'],end_sec=z['end_sec'],
        intersection_sec=max(0,min(z['end_sec'],e)-max(z['start_sec'],s)))
        for z in rec['segments'] if min(z['end_sec'],e)>max(z['start_sec'],s)]
csvout('E2_method_video_instance_audit.csv',I);save('E2_method_video_instance_audit.json',I)
strata=[]
for method in methods:
    rr=[r for r in I if r['method']==method]
    axes={'all':lambda r:'all','duration':lambda r:r['duration_tertile'],'class':lambda r:str(r['class_id']),
          'repeat_type':lambda r:r['repeat_type'],'video':lambda r:str(r['video_id']),
          'duration_x_class_x_repeat':lambda r:f"{r['duration_tertile']}|{r['class_id']}|{r['repeat_type']}"}
    for axis,fn in axes.items():
        for value in sorted(set(fn(r) for r in rr)):
            sub=[r for r in rr if fn(r)==value];matched=[r for r in sub if r['match_iou25']]
            errors=[abs(r[k]) for r in matched for k in ['start_error_sec','end_error_sec']]
            strata.append(dict(method=method,axis=axis,value=value,n=len(sub),zero_selected=sum(r['selected_unique_frames']==0 for r in sub),
                matched_iou25=len(matched),unmatched=len(sub)-len(matched),dominant_wrong_class=sum('dominant_wrong_class' in r['flags'] for r in sub),
                dominant_gap=sum('dominant_prediction_gap' in r['flags'] for r in sub),focus_spanned=sum(r['focus_spanned_with_other_gt'] for r in sub),
                matched_endpoint_count=len(errors),matched_boundary_mae_sec=statistics.mean(errors) if errors else None))
csvout('E2_stratified_diagnostics.csv',strata)
pairs=[]
for ma,mb in zip(methods[:-1],methods[1:]):
    for vid in sorted(V):
        a=next(r for r in P if r['method']==ma and r['video_id']==vid);b=next(r for r in P if r['method']==mb and r['video_id']==vid)
        row=dict(video_id=vid,from_method=ma,to_method=mb,from_k=a['k'],to_k=b['k'])
        for k in ['accuracy','macro_f1','edit','F1@10','F1@25','F1@50','matched_instances']:
            row[k+'_delta']=b[k]-a[k]
        pairs.append(row)
csvout('E2_video_paired_deltas.csv',pairs)
boundary=[]
for m in methods:
    for tol in ['2.0','5.0']:
        rr=[r for r in P if r['method']==m];tp=sum(r['boundary'][tol]['tp'] for r in rr);fp=sum(r['boundary'][tol]['fp'] for r in rr);fn=sum(r['boundary'][tol]['fn'] for r in rr)
        mae=sum((r['boundary'][tol]['matched_mae_sec'] or 0)*r['boundary'][tol]['tp'] for r in rr)/tp if tp else None
        boundary.append(dict(method=m,tolerance_sec=float(tol),tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn),matched_mae_sec=mae))
csvout('E2_boundary_tolerance.csv',boundary)
# Main figure: all metrics versus true mean frame budget, not nominal fps.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(11,4))
ordered=[next(m for m in M if m['method']==k) for k in methods];x=[m['mean_k'] for m in ordered]
for ax,keys in zip(axs,[['accuracy','macro_f1'],['edit','F1@10','F1@25','F1@50']]):
    for k in keys:ax.plot(x,[m[k]*100 for m in ordered],'-o',label=k)
    ax.set_xscale('log',base=2);ax.set_xticks(x,[f'{k:.1f}' for k in x]);ax.set_xlabel('Actual unique frames (mean over val10)');ax.set_ylabel('Score (%)');ax.grid(alpha=.2);ax.legend(fontsize=9)
axs[0].set_title('Operation labels');axs[1].set_title('Sequence and localization')
fig.suptitle('Four-class val10 · frozen 32B · fixed 256 × 192 · nested temporal grid');fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(O/f'E2_fair_curve.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
fig,axs=plt.subplots(2,5,figsize=(16,6),sharey=True)
for ax,vid in zip(axs.flat,sorted(V)):
    rr=[next(r for r in P if r['method']==m and r['video_id']==vid) for m in methods]
    for k in ['macro_f1','F1@25']:ax.plot([r['k'] for r in rr],[100*r[k] for r in rr],'-o',label=k)
    ax.set_xscale('log',base=2);ax.set_title(f'Video {vid}');ax.grid(alpha=.2);ax.set_ylim(0,105)
axs[0,0].legend(fontsize=8);fig.supxlabel('Actual unique frames');fig.supylabel('Score (%)');fig.tight_layout()
fig.savefig(O/'E2_per_video_curve.png',dpi=160);plt.close(fig)
for vid in sorted(V):
    fig,axs=plt.subplots(5,1,figsize=(13,6),sharex=True,gridspec_kw={'height_ratios':[1,1.4,1.4,1.4,1.4]})
    def bar(ax,c,s,e,y,h):ax.broken_barh([(s,e-s)],(y,h),facecolors=C[c],edgecolors='none')
    for g in G[str(vid)]:bar(axs[0],g['class_id'],g['start_sec'],g['end_sec'],.1,.8)
    axs[0].set_ylabel('GT')
    for ax,m,label in zip(axs[1:],methods,labels):
        r=next(r for r in P if r['method']==m and r['video_id']==vid);rec=raw[r['job_id']]
        for z in rec['segments']:bar(ax,z['phase_id'],z['start_sec'],z['end_sec'],.1,.45)
        t=rec['sampling']['frame_timestamps_sec'];ax.vlines(t,.65,.95,colors='black',lw=.5);ax.set_ylabel(label);ax.set_yticks([])
    for ax in axs:
        ax.set_ylim(0,1.05);ax.set_xlim(0,V[vid]['duration_sec'])
        for g in G[str(vid)]:ax.axvline(g['start_sec'],color='grey',lw=.4,alpha=.35)
    axs[0].set_yticks([]);axs[-1].set_xlabel('True video time (seconds)')
    fig.suptitle(f'Video {vid}: GT, predictions (colored bars), selected frames (black ticks)')
    fig.legend(handles=[Patch(color=C[i],label=s) for i,s in enumerate(['background/gap','Rhexis','Phaco','I/A','IOL'])],loc='lower center',ncol=5)
    fig.tight_layout(rect=[0,.05,1,.96]);fig.savefig(O/f'timeline_video_{vid}.png',dpi=160);plt.close(fig)
save('input_protocol_audit.json',dict(expected_predictions=40,new_predictions=34,exact_reuses=6,resolution=[256,192],
    all_parse_errors=sum(m['parse_errors'] for m in M),invalid_segments=sum(m['invalid_segments'] for m in M),output_limit_hits=sum(m['output_limit_hits'] for m in M),
    duration_tertile_cutpoints_sec=[q1,q2],duration_min_sec=min(all_dur),duration_max_sec=max(all_dur),
    notes=['Mirrored endpoint-preserving nested grids; nominal fps has a central-spacing exception, see exact indices and max gap audit.',
           'Same number/size of images does not eliminate Qwen temporal-pair spacing changes across densities.',
           'Instance coverage is not independently verified operational evidence.',
           'All 54 instances covered at every density; no zero-evidence claim from these settings.',
           'No causal recurrence conclusion: only 4 same-original-phase recurrences; 10 other rel4 repeats from label6+9 merge.']))
print('REPORT_DIR',O)
print('STRATA',json.dumps([r for r in strata if r['axis'] in ['all','duration','repeat_type']],ensure_ascii=False))
