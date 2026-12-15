#!/usr/bin/env python3
import collections,csv,json,pathlib,sys,time
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));from common import dump,legacy_modules
rwv,ev,matcher=legacy_modules();out=HERE/'evaluations'/f'e45_{time.time_ns()}';out.mkdir(parents=True,exist_ok=False)
videos={v['video_id']:v for v in json.loads((HERE/'manifests/val10_manifest.json').read_text())['videos']};gtall=json.loads((HERE/'audit/gt_all_annotated_intervals.json').read_text());gtt=json.loads((HERE/'audit/gt_target_instances.json').read_text());build=json.loads((HERE/'audit/E45_BUILD_RECORD.json').read_text())
base={}
for p in (HERE/'baseline_reused').glob('vid_*/prediction.json'):
 r=json.loads(p.read_text());r['method']='e2_uniform_0p0625fps';base[r['video_id']]=r
res={}
for p in (HERE/'results').glob('*/attempt_*/prediction.json'):
 r=json.loads(p.read_text());res[r['job_id']]=r

def evaluate(rec,focus_instance=None):
 v=videos[rec['video_id']];n=v['n_frames'];fps=v['fps'];gt=np.zeros(n,dtype=np.int32);known=np.zeros(n,dtype=bool)
 for z in gtall[str(rec['video_id'])]:gt[z['start_frame']:z['end_frame']]=z['class_id'];known[z['start_frame']:z['end_frame']]=True
 pred=ev['segments_to_frame_labels'](rec['segments'],n,fps);pr=ev['compress_runs'](pred);gr=ev['compress_runs'](gt);cm=np.bincount(gt[known]*5+pred[known],minlength=25).reshape(5,5);prf=matcher['prf'](cm);targets=[(x['class_id'],x['start_frame'],x['end_frame']) for x in gtt[str(rec['video_id'])]];matches,scores=matcher['match'](pr,targets,.25)
 counts={str(t):ev['segmental_f1'](pr,gr,t)[:3] for t in (.10,.25,.50)};row={'job_id':rec['job_id'],'method':rec['method'],'video_id':rec['video_id'],'k':rec['actual_k_used'],'input_tokens':rec['input_tokens'],'accuracy':float(cm.trace()/cm.sum()),'macro_f1':float(np.mean([x['f1'] for x in prf])),'edit':ev['edit_score']([x[0] for x in pr],[x[0] for x in gr])/100,'matched_instances':len(matches),'gt_instances':len(targets),'unmatched_instances':len(targets)-len(matches),'parse_error':rec['parse_error'],'invalid_segments':len(rec['invalid_segments']),'hit_max_new_tokens':rec['hit_max_new_tokens'],'segments_emitted':len(rec['segments']),'confusion':cm.tolist(),'per_class':prf,'counts':counts}
 for t,(tp,fp,fn) in counts.items():row[f'F1@{int(float(t)*100)}']=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0
 foc={'focus_matched':None,'focus_best_iou':None,'focus_dominant_class':None,'focus_flags':None}
 if focus_instance is not None:
  ti=next(i for i,x in enumerate(gtt[str(rec['video_id'])]) if x['target_instance']==focus_instance);x=gtt[str(rec['video_id'])][ti];best=int(scores[ti].argmax()) if scores.shape[1] else None;mi=matches.get(ti);dominant=int(np.bincount(pred[x['start_frame']:x['end_frame']],minlength=5).argmax());foc={'focus_matched':mi is not None,'focus_best_iou':float(scores[ti,best]) if best is not None else 0.0,'focus_dominant_class':dominant,'focus_flags':(['matched'] if mi is not None else ['unmatched'])+([] if dominant==x['class_id'] else ['dominant_not_gt'])}
 return {**row,**foc}
# E4 four cases; case tags are model-facing opaque, audit mapping is control-side.
tags=['case01','case02','case03','case04'];e4=[];e4rec=[]
for tag,r in zip(tags,build['e4']):
 vid=r['video_id'];k=len(json.loads((HERE/f'manifests/E2__nested_uniform_0p0625fps__vid{vid}.json').read_text())['pool_positions']);recs={'base':base[vid],'same':res[f'E45__e4_same_instance_recovery__k{k}__vid{vid}__{tag}'],'cross':res[f'E45__e4_cross_instance_recovery__k{k}__vid{vid}__{tag}']}
 evrows={a:evaluate(rec,r['target_instance']) for a,rec in recs.items()};row={'case_id':r['case_id'],'prism_case_tag':tag,'video_id':vid,'target_instance':r['target_instance'],'class_id':r['class_id'],'q_frames':len(r['source_pool_positions']),'same_candidate_similarity':r['same_instance']['similarity'],'cross_candidate_similarity':r['cross_instance']['similarity'],'quality_residual':r['same_quality_residual'],'motion_residual':r['same_motion_residual']}
 for arm,e in evrows.items():
  for metric in ('accuracy','macro_f1','edit','F1@10','F1@25','F1@50','matched_instances','focus_matched','focus_best_iou','focus_dominant_class','segments_emitted'):row[f'{arm}_{metric}']=e[metric]
 e4.append(row);e4rec.extend({'case_id':r['case_id'],'arm':a,**e} for a,e in evrows.items())
# E5 ten videos.
e5=[];e5rec=[]
for vid in sorted(videos):
 k=len(base[vid]['sampling']['frame_indices']);recs={'base':base[vid],'boundary':res[f'E45__e5_boundary_proxy__k{k}__vid{vid}__e5'],'interior':res[f'E45__e5_interior_proxy__k{k}__vid{vid}__e5']};ers={a:evaluate(x) for a,x in recs.items()};row={'video_id':vid,'class_id':next(r['class_id'] for r in build['e5'] if r['video_id']==vid)}
 for arm,e in ers.items():
  for metric in ('accuracy','macro_f1','edit','F1@10','F1@25','F1@50','matched_instances','unmatched_instances','segments_emitted'):row[f'{arm}_{metric}']=e[metric]
 e5.append(row);e5rec.extend({'video_id':vid,'arm':a,**e} for a,e in ers.items())
def pair_rows(e4mode=False):
 outrows=[];metrics=('accuracy','macro_f1','edit','F1@10','F1@25','F1@50','matched_instances','focus_best_iou') if e4mode else ('accuracy','macro_f1','edit','F1@10','F1@25','F1@50','matched_instances','unmatched_instances')
 for a,b in ([('same','base'),('cross','base'),('same','cross')] if e4mode else [('boundary','base'),('interior','base'),('boundary','interior')]):
  rr=[]
  for x in (e4rec if e4mode else e5rec):
   pass
  ids=sorted({x.get('case_id',x.get('video_id')) for x in (e4rec if e4mode else e5rec)})
  for ident in ids:
   da=next(x for x in (e4rec if e4mode else e5rec) if x.get('case_id',x.get('video_id'))==ident and x['arm']==a);db=next(x for x in (e4rec if e4mode else e5rec) if x.get('case_id',x.get('video_id'))==ident and x['arm']==b);rr.append({m:float(da[m])-float(db[m]) for m in metrics if isinstance(da[m],(int,float)) and isinstance(db[m],(int,float))})
  q={'comparison':f'{a}_minus_{b}','n':len(rr)}
  for m in metrics:
   vals=[x[m] for x in rr if m in x];wins=sum(v>1e-12 for v in vals);loss=sum(v<-1e-12 for v in vals);q[m]={'mean_delta':float(np.mean(vals)),'wins':wins,'losses':loss,'ties':len(vals)-wins-loss}
  outrows.append(q)
 return outrows
pair4=pair_rows(True);pair5=pair_rows(False)
# Separate case means from pooled data. E4 case means are required because video 856
# contributes two distinct recurrence instances and must not be weighted as one video.
e4metrics=[]
for arm in ('base','same','cross'):
 rows=[x for x in e4rec if x['arm']==arm]
 e4metrics.append({'arm':arm,'unit':'four_case_mean','n':len(rows),'accuracy':float(np.mean([x['accuracy'] for x in rows])),'macro_f1':float(np.mean([x['macro_f1'] for x in rows])),'edit':float(np.mean([x['edit'] for x in rows])),'F1@10':float(np.mean([x['F1@10'] for x in rows])),'F1@25':float(np.mean([x['F1@25'] for x in rows])),'F1@50':float(np.mean([x['F1@50'] for x in rows])),'matched_instances_mean':float(np.mean([x['matched_instances'] for x in rows])),'focus_matched_count':sum(bool(x['focus_matched']) for x in rows)})
e5metrics=[]
for arm in ('base','boundary','interior'):
 rows=[x for x in e5rec if x['arm']==arm];cm=np.sum([x['confusion'] for x in rows],axis=0);prf=matcher['prf'](cm);counts={t:np.sum([x['counts'][t] for x in rows],axis=0) for t in ('0.1','0.25','0.5')}
 e5metrics.append({'arm':arm,'unit':'ten_video_pooled','n':len(rows),'accuracy':float(cm.trace()/cm.sum()),'macro_f1':float(np.mean([x['f1'] for x in prf])),'edit':float(np.mean([x['edit'] for x in rows])),'F1@10':float(2*counts['0.1'][0]/(2*counts['0.1'][0]+counts['0.1'][1]+counts['0.1'][2])) if sum(counts['0.1']) else 0,'F1@25':float(2*counts['0.25'][0]/(2*counts['0.25'][0]+counts['0.25'][1]+counts['0.25'][2])) if sum(counts['0.25']) else 0,'F1@50':float(2*counts['0.5'][0]/(2*counts['0.5'][0]+counts['0.5'][1]+counts['0.5'][2])) if sum(counts['0.5']) else 0,'matched_instances':sum(x['matched_instances'] for x in rows),'gt_instances':sum(x['gt_instances'] for x in rows)})
for name,obj in [('E4_per_case.json',e4),('E4_records.json',e4rec),('E4_metrics.json',e4metrics),('E4_pair_summary.json',pair4),('E5_per_video.json',e5),('E5_records.json',e5rec),('E5_metrics.json',e5metrics),('E5_pair_summary.json',pair5)]:dump(out/name,obj)
for name,rows in [('E4_per_case.csv',e4),('E4_records.csv',e4rec),('E5_per_video.csv',e5),('E5_records.csv',e5rec)]:
 with (out/name).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
dump(out/'protocol.json',{'scope':'E4 four true recurrence cases and E5 ten boundary/internal time-position proxy cases','E4_arms':['base','same_instance_recovery','cross_instance_recovery'],'E5_arms':['base','boundary_proxy','interior_proxy'],'E4_note':'cross-instance uses real donor timestamps and changes time coverage/pair context','E5_note':'GT-time-position proxy only; no verified operation semantic contrast','metrics':'legacy four-class PRF, Edit, greedy segmental F1, one-to-one IoU25 instances','paired':'descriptive per-case/per-video deltas; no frame-level independence'})
print(out)
