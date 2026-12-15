"""Post-hoc four-class evaluation, legacy main metrics + 1:1 instance diagnostics."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
import sys,pathlib,json,csv,time,collections
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,dump,legacy_modules
rwv,ev,matcher=legacy_modules()
stamp=str(time.time_ns());OUT=ROOT/'evaluations'/stamp;OUT.mkdir(parents=True,exist_ok=False)
vs={v['video_id']:v for v in json.loads((ROOT/'manifests/val10_manifest.json').read_text())['videos']}
gtall=json.loads((ROOT/'audit/gt_all_annotated_intervals.json').read_text());gttarget=json.loads((ROOT/'audit/gt_target_instances.json').read_text())
records={}
for f in sorted((ROOT/'results').glob('*/attempt_*/prediction.json')):
 r=json.loads(f.read_text());records[r['job_id']]=(r,str(f))
for x in json.loads((ROOT/'manifests/reused_predictions.json').read_text()):
 r=json.loads(pathlib.Path(x['source']).read_text());r=dict(r,job_id=x['job_id'],method=x['method'],phase='E2',reused_original_method=r['method'])
 records[r['job_id']]=(r,x['source'])
pv=[];inst=[];group=collections.defaultdict(list)
def prf(cm):return matcher['prf'](cm)
for jid,(r,path) in records.items():
 vid=r['video_id'];v=vs[vid];fps=v['fps'];n=v['n_frames'];g=np.zeros(n,dtype=np.int32);known=np.zeros(n,dtype=bool)
 for a in gtall[str(vid)]:g[a['start_frame']:a['end_frame']]=a['class_id'];known[a['start_frame']:a['end_frame']]=True
 p=ev['segments_to_frame_labels'](r['segments'],n,fps);pr=ev['compress_runs'](p);gr=ev['compress_runs'](g)
 cm=np.bincount(g[known]*5+p[known],minlength=25).reshape(5,5);per=prf(cm)
 counts={str(t):ev['segmental_f1'](pr,gr,t)[:3] for t in [.1,.25,.5]}
 gs=[(x['class_id'],x['start_frame'],x['end_frame']) for x in gttarget[str(vid)]]
 matches,mat=matcher['match'](pr,gs,.25);selected=np.array(r['sampling']['frame_timestamps_sec'])
 boundary_errors=[];correctclassframes=int(np.sum((g[known]==p[known])&(g[known]>0)));totalgtboundaries=2*len(gs)
 boundary_diag={}
 # Same-class and same endpoint type; maximum-cardinality 1:1 at each tolerance.
 for tol in [2.,5.]:
  tp=0;errs=[];pbound=sum(len(pr) for _ in [0])*2
  for c in range(1,5):
   for endpoint in [1,2]:
    a=[s[endpoint]/fps for s in gs if s[0]==c];b=[s[endpoint]/fps for s in pr if s[0]==c]
    if not a or not b:continue
    dist=np.abs(np.array(a)[:,None]-np.array(b)[None,:]);cost=(dist<=tol)*10000+np.maximum(0,1-dist/(tol+1))
    from scipy.optimize import linear_sum_assignment
    rr,cc=linear_sum_assignment(-cost)
    hit=[(i,j) for i,j in zip(rr,cc) if dist[i,j]<=tol];tp+=len(hit);errs.extend(float(dist[i,j]) for i,j in hit)
  boundary_diag[str(tol)]=dict(tp=tp,fp=pbound-tp,fn=totalgtboundaries-tp,matched_mae_sec=float(np.mean(errs)) if errs else None)
 for i,a in enumerate(gttarget[str(vid)]):
  s=a['start_sec'];e=a['end_sec'];c=a['class_id'];picked=selected[(selected>=s)&(selected<e)];j=matches.get(i);best=int(mat[i].argmax()) if mat.shape[1] and mat[i].max()>0 else None
  matchedpred=pr[j] if j is not None else None;start_err=(matchedpred[1]/fps-s) if matchedpred else None;end_err=(matchedpred[2]/fps-e) if matchedpred else None
  if matchedpred:boundary_errors.extend([abs(start_err),abs(end_err)])
  hist=np.bincount(p[a['start_frame']:a['end_frame']],minlength=5);dom=int(hist.argmax());flags=[]
  if not len(picked):flags.append('zero_selected')
  if dom not in [0,c]:flags.append('dominant_wrong_class')
  if dom==0:flags.append('dominant_prediction_gap')
  if best is not None and mat[i,best]<.25:flags.append('same_class_boundary_iou_below_25')
  spanning=any(z[0]==c and sum(h[0]==c and max(0,min(z[2],h[2])-max(z[1],h[1]))/(h[2]-h[1])>=.25 for h in gs)>1 for z in pr)
  if spanning:flags.append('some_same_class_prediction_spans_multiple_instances')
  inst.append(dict(job_id=jid,method=r['method'],phase=r['phase'],video_id=vid,**a,selected_unique_frames=len(picked),selected_timestamps=picked.tolist(),match_iou25=j is not None,best_same_class_iou=float(mat[i,best]) if best is not None else 0,matched_start_sec=matchedpred[1]/fps if matchedpred else None,matched_end_sec=matchedpred[2]/fps if matchedpred else None,start_error_sec=start_err,end_error_sec=end_err,dominant_class=dom,wrong_class_frame_fraction=float((hist.sum()-hist[c]-hist[0])/hist.sum()),flags=flags))
 row=dict(job_id=jid,method=r['method'],phase=r['phase'],video_id=vid,k=r['actual_k_used'],input_tokens=r['input_tokens'],accuracy=float(cm.trace()/cm.sum()),macro_f1=float(np.mean([x['f1'] for x in per])),per_class=per,confusion=cm.tolist(),edit=ev['edit_score']([x[0] for x in pr],[x[0] for x in gr])/100,counts=counts,boundary=boundary_diag,matched_instances=len(matches),gt_instances=len(gs),unmatched_instances=len(gs)-len(matches),matched_boundary_mae_sec=float(np.mean(boundary_errors)) if boundary_errors else None,gen_sec=r['gen_sec'],peak_gib=r['peak_allocated_gib'],parse_error=r['parse_error'],invalid_segments=len(r['invalid_segments']),hit_max_new_tokens=r['hit_max_new_tokens'],source=path)
 for t,cn in counts.items():tp,fp,fn=cn;row[f'F1@{int(float(t)*100)}']=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
 pv.append(row);group[r['method']].append(row)
summary=[]
for method,rows in sorted(group.items()):
 cm=np.sum([x['confusion'] for x in rows],axis=0);per=prf(cm)
 metric=dict(method=method,completed=len(rows),expected=10 if rows[0]['phase']=='E2' else None,video_ids=sorted(x['video_id'] for x in rows),mean_k=float(np.mean([x['k'] for x in rows])),accuracy=float(cm.trace()/cm.sum()),macro_f1=float(np.mean([x['f1'] for x in per])),per_class=per,confusion=cm.tolist(),edit=float(np.mean([x['edit'] for x in rows])),unmatched_instances=sum(x['unmatched_instances'] for x in rows),gt_instances=sum(x['gt_instances'] for x in rows),parse_errors=sum(bool(x['parse_error']) for x in rows),invalid_segments=sum(x['invalid_segments'] for x in rows),output_limit_hits=sum(x['hit_max_new_tokens'] for x in rows),mean_input_tokens=float(np.mean([x['input_tokens'] for x in rows])),mean_gen_sec=float(np.mean([x['gen_sec'] for x in rows])),peak_gib=max(x['peak_gib'] for x in rows))
 for t in [.1,.25,.5]:
  tp,fp,fn=np.sum([x['counts'][str(t)] for x in rows],axis=0);metric[f'F1@{int(t*100)}']=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0
 summary.append(metric)
for name,obj in [('metrics.json',summary),('per_video.json',pv),('instances.json',inst)]:dump(OUT/name,obj)
for name,rows in [('metrics.csv',summary),('per_video.csv',pv),('instances.csv',inst)]:
 with (OUT/name).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})
dump(OUT/'protocol.json',dict(primary='Same legacy frame rasterizer, fixed4-class PRF, legacy Edit/greedy segmental F1; known background FP included',instance='Same-class maximum-cardinality IoU25 one-to-one then max IoU',boundary='Signed errors and absolute MAE only for matched instances; always paired with unmatched count. Additional endpoint/class-specific one-to-one tolerance2s/5s TP/FP/FN.',intervals='GT inclusive end+1; selection [start,end); prediction rounded to nearest native frame',caveats=['Instance same-class spanning flag is class-level diagnostic, not causal merging proof','Rel4 combines source6/9; repeat original-phase status separately recorded','No p values from correlated frames','Partial groups not presented as complete val10']))
print('EVALUATED',OUT,flush=True)
for m in summary:print(json.dumps({k:v for k,v in m.items() if k not in ['per_class','confusion']}),flush=True)
