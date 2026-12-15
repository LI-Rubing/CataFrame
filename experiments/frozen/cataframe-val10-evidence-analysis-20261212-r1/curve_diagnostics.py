"""Existing val10, FOUR target classes; CPU analysis, no inference."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
import ast,csv,json,hashlib,pathlib,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-val10-evidence-analysis-20261212-r1')
R=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-rel4-32b-20261212')
METHODS=['uniform0.25fps','uniform0.5fps','uniform1fps']
FPS=[.25,.5,1.]
NAMES=['Rhexis','Phaco','I/A incl. OVD','IOL']
records=json.loads((P/'source_records_val_only.json').read_text())
by={(x['method'],x['video_id']):x for x in records}
videos={x['video_id']:x for x in json.loads((P/'val_manifest.json').read_text())['videos']}
gt=json.loads((P/'gt_val_only.json').read_text())
metrics={x['method']:x for x in json.loads((P/'metrics_val_only.json').read_text())}
pv={(x['method'],x['video_id']):x for x in json.loads((P/'per_video_val_only.json').read_text())}
audits=json.loads((P/'uniform_interface_audits_val_only.json').read_text())
audit={(x['method'],x['video_id']):x['audit'] for x in audits}
controls=json.loads((P/'matched_k_control_records_val_only.json').read_text())
for x in controls:by[x['record']['method'],x['record']['video_id']]=x['record']
def dump(name,obj):
 with (P/name).open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def csvout(name,rows):
 with (P/name).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
src=R/'eval_val10_compare_source.py'
ns={'np':np}
tree=ast.parse(src.read_text())
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[]),str(src),'exec'),ns)
def prf(cm):
 out=[]
 for c in range(1,5):
  tp=int(cm[c,c]);fp=int(cm[:,c].sum())-tp;fn=int(cm[c,:].sum())-tp
  out.append(dict(class_id=c,tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0))
 return out
cache={}
def evaluate_one(rec):
 vid=rec['video_id'];v=videos[vid];n=v['n_frames'];fps=v['fps']
 g=np.zeros(n,dtype=np.int32);known=np.zeros(n,dtype=bool)
 for a in gt[str(vid)]:g[a['start_frame']:a['end_frame']]=a['class_id'];known[a['start_frame']:a['end_frame']]=True
 p=ns['segments_to_frame_labels'](rec['segments'],n,fps)
 cm=np.bincount(g[known]*5+p[known],minlength=25).reshape(5,5)
 gr=ns['compress_runs'](g);pr=ns['compress_runs'](p)
 cnt={str(t):list(ns['segmental_f1'](pr,gr,t)[:3]) for t in [.1,.25,.5]}
 return dict(cm=cm.tolist(),counts=cnt,edit=ns['edit_score']([x[0] for x in pr],[x[0] for x in gr])/100)
for key,rec in by.items():cache[key]=evaluate_one(rec)
def aggregate(keys):
 cm=sum((np.array(cache[k]['cm']) for k in keys),start=np.zeros((5,5),dtype=np.int64));per=prf(cm)
 out=dict(n=len(keys),video_ids=[k[1] for k in keys],accuracy=float(cm.trace()/cm.sum()),macro_f1=float(np.mean([x['f1'] for x in per])),per_class=per,edit=float(np.mean([cache[k]['edit'] for k in keys])),confusion=cm.tolist())
 for t in [.1,.25,.5]:
  tp,fp,fn=np.sum([cache[k]['counts'][str(t)] for k in keys],axis=0);out[f'F1@{int(t*100)}']=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0
 return out
checks=[]
for method in set(x['method'] for x in records):
 a=aggregate([(method,v) for v in videos]);m=metrics[method]
 for k,mk in [('accuracy','accuracy_known_timeline'),('macro_f1','macro_f1_4'),('edit','edit_mean'),('F1@10','F1@10'),('F1@25','F1@25'),('F1@50','F1@50')]:
  delta=abs(a[k]-m[mk]);assert delta<1e-10,(method,k,delta)
 checks.append(dict(method=method,passed=True))
consistent=[v for v in videos if len({tuple(audit[m,v]['processor_resolution']) for m in METHODS})==1]
changed=[v for v in videos if v not in consistent]
curve=[];dims=[];pervideo=[];leave=[];subgroups=[]
inst=list(csv.DictReader((P/'gt_instance_audit.csv').open()))
for method,fps in zip(METHODS,FPS):
 a=aggregate([(method,v) for v in videos]);z=[by[method,v] for v in videos]
 curve.append(dict(method=method,fps=fps,video_count=10,mean_k=float(np.mean([x['actual_k_used'] for x in z])),mean_input_tokens=float(np.mean([x['input_tokens'] for x in z])),mean_gen_sec=float(np.mean([x['gen_sec'] for x in z])),mean_total_sec=float(np.mean([x['total_sec'] for x in z])),accuracy=a['accuracy'],macro_f1=a['macro_f1'],edit=a['edit'],**{k:a[k] for k in ['F1@10','F1@25','F1@50']},**{f'class_{x["class_id"]}_f1':x['f1'] for x in a['per_class']}))
 for v in videos:
  rec=by[method,v];au=audit[method,v];s=rec['sampling'];post=au['processor_resolution'];pre=s['resized_resolution']
  dims.append(dict(method=method,video_id=v,frames=rec['actual_k_used'],pre_width=pre[0],pre_height=pre[1],post_width=post[0],post_height=post[1],spatial_area_retained=post[0]*post[1]/(pre[0]*pre[1]),grid_thw=str(au['video_grid_thw']),video_tokens=au['video_token_count'],input_tokens=au['input_token_count'],max_position_embeddings=au['max_position_embeddings'],output_tokens=rec['output_tokens'],parse_error=rec['parse_error'],invalid_segments=len(rec['invalid_segments']),hit_max_new_tokens=rec['hit_max_new_tokens']))
  q=pv[method,v];pervideo.append(dict(method=method,fps=fps,video_id=v,k=q['actual_k'],macro_f1=q['macro_f1_4'],f1_50=q['F1@50'],post_resolution=str(post)))
  aa=aggregate([(method,w) for w in videos if w!=v]);leave.append(dict(method=method,excluded_video=v,macro_f1=aa['macro_f1'],f1_50=aa['F1@50']))
 for tag,ids in [('all10',list(videos)),('same_processor_size6',consistent),('processor_changed4',changed),('exclude921_sensitivity',[v for v in videos if v!=921])]:
  aa=aggregate([(method,v) for v in ids]);subgroups.append(dict(method=method,group=tag,**aa))
csvout('four_class_uniform_curve.csv',curve);csvout('uniform_processor_size_audit.csv',dims);csvout('uniform_per_video_curve.csv',pervideo);csvout('uniform_leave_one_video_out.csv',leave);dump('uniform_subgroup_sensitivity.json',subgroups)
matchedkeys=[];pairs=[]
for v in videos:
 k=by['maxinfo_fast',v]['actual_k_used'];cm='uniform_match_k'+str(k)
 if (cm,v) not in by:
  assert by['uniform0.25fps',v]['actual_k_used']==k;cm='uniform0.25fps'
 matchedkeys.append((cm,v));mi=aggregate([('maxinfo_fast',v)]);un=aggregate([(cm,v)])
 pairs.append(dict(video_id=v,k=k,control_method=cm,maxinfo_macro_f1=mi['macro_f1'],uniform_macro_f1=un['macro_f1'],delta=mi['macro_f1']-un['macro_f1']))
csvout('maxinfo_actual_k_pairs.csv',pairs)
dump('curve_analysis_details.json',dict(scope='Four-class val10, existing outputs only',same_size_video_ids=consistent,changed_size_video_ids=changed,checks_reusing_legacy_evaluator=checks,subgroups=subgroups,matched_k_maxinfo=aggregate([('maxinfo_fast',v) for v in videos]),matched_k_uniform=aggregate(matchedkeys),matched_k_note='Controls are native uniform; selectors use cached candidate pool. Equal K does not equal identical candidate pool.',evaluator_source=str(src),evaluator_source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()))
# Detailed figure: no interpolation, no added inference points.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
for name,col in [('accuracy','#666666'),('macro_f1','#286f9e'),('edit','#ac7339'),('F1@50','#ae4857')]:axs[0,0].plot(FPS,[x[name]*100 for x in curve],'-o',label=name,color=col)
axs[0,0].set(title='All val10: frame and sequence metrics',ylabel='Score (%)');axs[0,0].legend(fontsize=8)
for c,name in enumerate(NAMES,1):axs[0,1].plot(FPS,[x[f'class_{c}_f1']*100 for x in curve],'-o',label=name)
axs[0,1].set(title='Four target classes: pooled frame F1',ylabel='F1 (%)');axs[0,1].legend(fontsize=8)
for v in videos:
 yy=[pv[m,v]['macro_f1_4']*100 for m in METHODS];axs[0,2].plot(FPS,yy,'-o',alpha=.7,linewidth=1,label=str(v))
axs[0,2].set(title='Every validation video',ylabel='Macro-F1 (%)');axs[0,2].legend(ncol=2,fontsize=7)
for tag,label in [('all10','All 10 (mixed sizes at 1fps)'),('same_processor_size6','Same-size six videos'),('exclude921_sensitivity','Exclude 921 (sensitivity only)')]:
 yy=[next(x['macro_f1']*100 for x in subgroups if x['method']==m and x['group']==tag) for m in METHODS];axs[1,0].plot(FPS,yy,'-o',label=label)
axs[1,0].set(title='Sensitivity: different video composition',ylabel='Macro-F1 (%)');axs[1,0].legend(fontsize=7)
for flag,label in [('False','First rel4 instance (n=40)'),('True','Repeat rel4 instance (n=14)')]:
 yy=[]
 for m in METHODS:
  rr=[x for x in inst if x['method']==m and x['repeated_rel4']==flag];yy.append(100*sum(x['match_iou25']=='True' for x in rr)/len(rr))
 axs[1,1].plot(FPS,yy,'-o',label=label)
axs[1,1].set(title='Same-class 1:1 IoU25 instance matching',ylabel='Matched GT instances (%)');axs[1,1].legend(fontsize=7)
axs[1,2].plot(FPS,[x['mean_input_tokens'] for x in curve],'-o',label='Mean input tokens');axs[1,2].set(title='Actual input cost',ylabel='Input tokens');ax2=axs[1,2].twinx();ax2.plot(FPS,[x['mean_gen_sec'] for x in curve],'s--',color='#ac7339');ax2.set_ylabel('Mean generation seconds',color='#ac7339')
for ax in axs.flat:ax.set_xticks(FPS,['0.25','0.5','1']);ax.set_xlabel('Uniform sampling rate (fps)');ax.grid(alpha=.2)
fig.suptitle('Frozen Qwen3-VL-32B, v2 prompt, FOUR-class full-video task\nExisting validation results only; 1fps changes processor size for 4/10 videos',fontsize=13)
fig.savefig(P/'four_class_uniform_diagnostics.png',dpi=160);fig.savefig(P/'four_class_uniform_diagnostics.pdf');plt.close(fig)
print(json.dumps(dict(curve=curve,same_size=consistent,changed=changed,subgroup_mf1=[dict(method=x['method'],group=x['group'],macro_f1=x['macro_f1']) for x in subgroups],matched_k_maxinfo=aggregate([('maxinfo_fast',v) for v in videos])['macro_f1'],matched_k_uniform=aggregate(matchedkeys)['macro_f1'],matched_k_wins=sum(x['delta']>0 for x in pairs)),ensure_ascii=False),flush=True)
