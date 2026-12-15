"""CPU-only, post-inference rel4 evaluation. Never imported by selection/inference."""
import ast,csv,hashlib,json,os,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'eval_val10_compare_source.py'
ns={'np':np}
tree=ast.parse(SRC.read_text());functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
exec(compile(ast.Module(body=functions,type_ignores=[]),str(SRC),'exec'),ns)
MAP={3:1,5:2,6:3,9:3,8:4}
GT=Path('@@CATAFRAME_ANNOTATIONS@@')
def prf(cm):
 out=[]
 for c in range(1,5):
  tp=int(cm[c,c]);fp=int(cm[:,c].sum())-tp;fn=int(cm[c,:].sum())-tp
  p=tp/(tp+fp) if tp+fp else 0;r=tp/(tp+fn) if tp+fn else 0;f=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
  out.append(dict(class_id=c,tp=tp,fp=fp,fn=fn,precision=p,recall=r,f1=f))
 return out
def match(pred,gt,thr):
 matrix=np.zeros((len(gt),len(pred)))
 for i,(c,s,e) in enumerate(gt):
  for j,(d,t,u) in enumerate(pred):
   if c==d:matrix[i,j]=max(0,min(e,u)-max(s,t))/(max(e,u)-min(s,t))
 if not matrix.size:return {},matrix
 # Max cardinality above threshold, then max IoU, same-class one-to-one.
 rows,cols=linear_sum_assignment(-((matrix>=thr).astype(float)*10000+matrix))
 return {int(i):int(j) for i,j in zip(rows,cols) if matrix[i,j]>=thr},matrix

def evaluate():
 manifest=json.loads((ROOT/'manifest.json').read_text());vmap={v['video_id']:v for v in manifest['videos']};gt=defaultdict(list)
 for r in csv.DictReader(GT.open()):gt[int(r['video_id'])].append(r)
 groups=defaultdict(list)
 for p in (ROOT/'results').glob('*/*/video_*/attempt_*/prediction.json'):
  r=json.loads(p.read_text());groups[(r['split'],r['method'])].append((p,r))
 out=ROOT/f'evaluation_{time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())}';out.mkdir(exist_ok=False)
 metrics=[];rows=[];instances=[]
 for (split,method),records in sorted(groups.items()):
  # A successful retry supersedes a previous prediction only in this summary; all attempts retained.
  records={r['video_id']:(p,r) for p,r in sorted(records,key=lambda t:str(t[0]))}
  cmall=np.zeros((5,5),dtype=np.int64);fcounts={t:np.zeros(3,dtype=np.int64) for t in [.1,.25,.5]};accnums=np.zeros(2,dtype=np.int64);nframes=0;allcorrect=0;targetnums=np.zeros(2,dtype=np.int64);edit=[];reps=0;rephits=0;overlap=0
  for vid,(path,r) in sorted(records.items()):
   v=vmap[vid];fps=v['fps'];n=v['n_frames'];orig=np.zeros(n,dtype=np.int32);g=np.zeros(n,dtype=np.int32);gs=[]
   for ann in gt[vid]:
    phase=int(ann['phase_id']);s=int(ann['start_frame']);e=int(ann['end_frame'])+1
    orig[s:e]=phase;g[s:e]=MAP.get(phase,0)
    if phase in MAP:gs.append((MAP[phase],s,e))
   g_runs=ns['compress_runs'](g);p=ns['segments_to_frame_labels'](r['segments'],n,fps);p_runs=ns['compress_runs'](p)
   # Historical frame rasterization: rounded frame boundaries; last segment wins on overlaps.
   segs=sorted(r['segments'],key=lambda x:x['start_sec']);overlaps=sum(max(0,min(a['end_sec'],b['end_sec'])-max(a['start_sec'],b['start_sec'])) for i,a in enumerate(segs) for b in segs[i+1:]);overlap+=int(overlaps>0)
   known=orig>0;target=g>0;cm=np.bincount((g[known]*5+p[known]),minlength=25).reshape(5,5);cmall+=cm
   correct=int(np.count_nonzero(p[known]==g[known]));denom=int(known.sum());accnums+=[correct,denom];nframes+=n;allcorrect+=int(np.count_nonzero(p==g));tc=int(np.count_nonzero(p[target]==g[target]));td=int(target.sum());targetnums+=[tc,td]
   ed=ns['edit_score']([a[0] for a in p_runs],[a[0] for a in g_runs]);edit.append(ed);fvals={}
   for t in fcounts:
    tp,fp,fn,ff=ns['segmental_f1'](p_runs,g_runs,t);fcounts[t]+=[tp,fp,fn];fvals[f'F1@{int(t*100)}']=ff/100
   matches,ious=match(p_runs,gs,.25);seen=set();ts=r['sampling']['frame_timestamps_sec'];sel=np.asarray(ts)
   for i,(c,s,e) in enumerate(gs):
    repeated=c in seen;seen.add(c);reps+=int(repeated);rephits+=int(repeated and i in matches)
    picked=sel[(sel>=s/fps)&(sel<e/fps)];j=matches.get(i);pred=p_runs[j] if j is not None else None
    instances.append(dict(split=split,method=method,video_id=vid,gt_instance=i,class_id=c,start_sec=s/fps,end_sec=e/fps,duration_sec=(e-s)/fps,repeated=repeated,selected_unique_frames=len(picked),selected_timestamps=picked.tolist(),match_iou25=j is not None,pred_class=pred[0] if pred else None,pred_start=pred[1]/fps if pred else None,pred_end=pred[2]/fps if pred else None,iou=float(ious[i,j]) if j is not None else 0))
   per=prf(cm);rows.append(dict(split=split,method=method,video_id=vid,accuracy_known_timeline=correct/denom if denom else None,accuracy_full_timeline=float(np.mean(p==g)),accuracy_target_only=tc/td if td else None,macro_f1_4=float(np.mean([x['f1'] for x in per])),edit=ed/100,**fvals,actual_k=r['actual_k_used'],select_sec=r['select_sec'],gen_sec=r['gen_sec'],peak_allocated_gib=r['peak_allocated_gib'],parse_error=r['parse_error'],invalid_segments=len(r['invalid_segments']),predicted_overlap_sec=overlaps,previous_test20_exposed=v['previous_test20_exposed'],source=str(path)))
  per=prf(cmall);metric=dict(split=split,method=method,completed=len(records),expected=10 if split=='val' else 91,accuracy_known_timeline=float(accnums[0]/accnums[1]) if accnums[1] else None,accuracy_full_timeline=allcorrect/nframes if nframes else None,accuracy_target_only=float(targetnums[0]/targetnums[1]) if targetnums[1] else None,macro_f1_4=float(np.mean([x['f1'] for x in per])),edit_mean=float(np.mean(edit))/100,confusion_0_background_then_1_to_4=cmall.tolist(),per_class=per,repeated_gt_instances=reps,repeated_matched_iou25=rephits,repeated_recall_iou25=rephits/reps if reps else None,videos_with_prediction_overlap=overlap)
  for t,(tp,fp,fn) in fcounts.items():metric[f'F1@{int(t*100)}']=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0
  metrics.append(metric)
 for name,data in [('metrics.json',metrics),('per_video.json',rows),('instance_audit.json',instances)]:
  with (out/name).open('x') as f:json.dump(data,f,indent=2)
 if rows:
  with (out/'per_video.csv').open('x') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 protocol=dict(mapping=MAP,intervals='[start,end), source inclusive end+1',primary_accuracy='All frames with original 10-phase GT annotation; mapped non-target classes are background0. Unknown/unannotated excluded.',macro_f1='Fixed four target classes; FP on annotated non-target frames counted. No background F1 in macro.',secondary='Full axis accuracy includes unlabeled as background; target-only accuracy alone ignores non-target false positives and is supplementary.',segments='Reuse historical evaluator segmental_f1 and edit; background runs excluded. Last-listed prediction wins on overlapping rasterized frames, overlap reported separately.',repeated='Original mapped target GT instances; maximum-cardinality same-class IoU25 one-to-one matching, then maximize IoU. Never count predicted repeated quantities as recall.',limitations=['Historical frame rasterization rounds boundaries to nearest frame.','Rel4 merges original phases6 and9; repeated class3 may reflect this taxonomy rather than same original phase recurrence.','Legacy segmental matching is greedy, retained for comparability; repeated diagnostic uses bipartite matching.','Adaptations and candidate pool differences listed in FROZEN_PLAN; no strict official reproduction claim.'],gt_sha256=hashlib.sha256(GT.read_bytes()).hexdigest(),evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),frozen_plan_sha256=hashlib.sha256((ROOT/'FROZEN_PLAN.json').read_bytes()).hexdigest())
 (out/'evaluation_protocol.json').write_text(json.dumps(protocol,indent=2));print('CPU_EVAL_SAVED',out,'groups',len(metrics),flush=True)
if __name__=='__main__':evaluate()
