#!/usr/bin/env python3
"""Post-hoc GT evaluator; never imported by selection or inference."""
import argparse,csv,json,pathlib,sys,time
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,legacy_modules,atomic_json,MAP
rwv,ev,matcher=legacy_modules();GT=pathlib.Path('@@CATAFRAME_ANNOTATIONS@@')
ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['val','test'],required=True);ap.add_argument('--methods',default='',help='optional comma-separated method subset');args=ap.parse_args();method_filter=set(x for x in args.methods.split(',') if x);d,vmap=manifest(args.split);videos=[v for v in d['videos'] if v.get('split',args.split)==args.split]
gt=defaultdict(list)
for row in csv.DictReader(GT.open()):gt[int(row['video_id'])].append(row)
records=defaultdict(dict)
for p in sorted((ROOT/'results').glob('*/attempt_*/prediction.json')):
 r=json.loads(p.read_text())
 if r.get('split')!=args.split:continue
 if method_filter and r['method'] not in method_filter:continue
 records[r['method']][int(r['video_id'])]=(r,p)
out=ROOT/'evaluations'/f'{args.split}_{time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())}';out.mkdir(parents=True,exist_ok=False)
per_video=[];instances=[];metrics=[]
for method,byvid in sorted(records.items()):
 cmall=np.zeros((5,5),dtype=np.int64);accnums=np.zeros(2,dtype=np.int64);fullnums=np.zeros(2,dtype=np.int64);targetnums=np.zeros(2,dtype=np.int64);fcounts={t:np.zeros(3,dtype=np.int64) for t in (.1,.25,.5)};edits=[];reps=rephits=overlap=0;methods_rows=[]
 for vid in sorted(byvid):
  r,path=byvid[vid];v=vmap[vid];fps=float(v['fps']);n=int(v['n_frames']);orig=np.zeros(n,dtype=np.int32);g=np.zeros(n,dtype=np.int32);target_instances=[]
  for ann in gt[vid]:
   phase=int(ann['phase_id']);s=int(ann['start_frame']);e=int(ann['end_frame'])+1;orig[s:e]=phase;g[s:e]=MAP.get(phase,0)
   if phase in MAP:target_instances.append((MAP[phase],s,e))
  g_runs=ev['compress_runs'](g);pred=ev['segments_to_frame_labels'](r['segments'],n,fps);p_runs=ev['compress_runs'](pred)
  segs=sorted(r['segments'],key=lambda x:x['start_sec']);ov=sum(max(0,min(a['end_sec'],b['end_sec'])-max(a['start_sec'],b['start_sec'])) for i,a in enumerate(segs) for b in segs[i+1:]);overlap+=int(ov>0)
  known=orig>0;target=g>0;cm=np.bincount(g[known]*5+pred[known],minlength=25).reshape(5,5);cmall+=cm
  vc=int(np.count_nonzero(pred[known]==g[known]));vd=int(known.sum());vfull=int(np.count_nonzero(pred==g));vt=int(np.count_nonzero(pred[target]==g[target]));vtd=int(target.sum())
  accnums += [vc,vd];fullnums += [vfull,n];targetnums += [vt,vtd]
  ed=ev['edit_score']([x[0] for x in p_runs],[x[0] for x in g_runs]);edits.append(ed);fvals={}
  for t in fcounts:
   tp,fp,fn,ff=ev['segmental_f1'](p_runs,g_runs,t);fcounts[t]+=[tp,fp,fn];fvals[f'F1@{int(t*100)}']=ff/100
  per=matcher['prf'](cm);matches,ious=matcher['match'](p_runs,target_instances,.25);seen=set();sel=np.asarray(r['sampling']['frame_timestamps_sec'],dtype=float)
  for i,(c,s,e) in enumerate(target_instances):
   repeated=c in seen;seen.add(c);reps+=int(repeated);rephits+=int(repeated and i in matches)
   picked=sel[(sel>=s/fps)&(sel<e/fps)];j=matches.get(i);pr=p_runs[j] if j is not None else None
   instances.append(dict(method=method,video_id=vid,gt_instance=i,class_id=c,start_sec=s/fps,end_sec=e/fps,duration_sec=(e-s)/fps,repeated=repeated,selected_unique_frames=len(picked),selected_timestamps=picked.tolist(),match_iou25=j is not None,pred_class=pr[0] if pr else None,pred_start=pr[1]/fps if pr else None,pred_end=pr[2]/fps if pr else None,iou=float(ious[i,j]) if j is not None else 0.0))
  row=dict(method=method,video_id=vid,accuracy_known_timeline=vc/vd if vd else None,accuracy_full_timeline=vfull/n if n else None,accuracy_target_only=vt/vtd if vtd else None,macro_f1_4=float(np.mean([x['f1'] for x in per])),edit=ed/100,**fvals,actual_k=r['actual_k_used'],target_k=r.get('target_k'),parse_error=r.get('parse_error'),invalid_segments=len(r.get('invalid_segments',[])),predicted_overlap_sec=ov,gen_sec=r.get('gen_sec'),select_sec=None,source=str(path))
  methods_rows.append(row);per_video.append(row)
 per=matcher['prf'](cmall);metric=dict(method=method,completed=len(methods_rows),expected=len(videos),missing_video_ids=sorted(set(int(v['video_id']) for v in videos)-set(byvid)),mean_k=float(np.mean([r['actual_k'] for r in methods_rows])),accuracy=float(accnums[0]/accnums[1]),accuracy_full_timeline=float(fullnums[0]/fullnums[1]),accuracy_target_only=float(targetnums[0]/targetnums[1]),macro_f1=float(np.mean([x['f1'] for x in per])),edit=float(np.mean(edits)/100),confusion=cmall.tolist(),per_class=per,matched_instances=sum(x['match_iou25'] for x in instances if x['method']==method),gt_instances=sum(1 for x in instances if x['method']==method),parse_errors=sum(bool(x['parse_error']) for x in methods_rows),invalid_segments=sum(x['invalid_segments'] for x in methods_rows),videos_with_prediction_overlap=overlap,mean_gen_sec=float(np.mean([x['gen_sec'] for x in methods_rows])),peak_gib=max(r['peak_allocated_gib'] for r,_ in byvid.values()),repeated_gt_instances=reps,repeated_matched_iou25=rephits)
 for t,(tp,fp,fn) in fcounts.items():metric[f'F1@{int(t*100)}']=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.0
 metric['primary_aggregate']=float(np.mean([metric['macro_f1'],metric['edit'],metric['F1@25'],metric['F1@50']]));metrics.append(metric)
# Pairwise per-video deltas against uniform.
by={(r['method'],r['video_id']):r for r in per_video};pair_rows=[];pair_summary=[]
for method in sorted(records):
 if method=='uniform_common1fps':continue
 rows=[]
 for vid in sorted(byvid_keys:=set(int(v['video_id']) for v in videos)):
  a=by.get((method,vid));b=by.get(('uniform_common1fps',vid))
  if not a or not b:continue
  z=dict(comparison=f'{method}_minus_uniform_common1fps',method=method,video_id=vid)
  for key in ('accuracy','macro_f1','edit','F1@10','F1@25','F1@50','actual_k','primary_aggregate'):
   if key=='accuracy':aa=a['accuracy_known_timeline'];bb=b['accuracy_known_timeline']
   elif key=='macro_f1':aa=a['macro_f1_4'];bb=b['macro_f1_4']
   elif key=='primary_aggregate':aa=np.mean([a['macro_f1_4'],a['edit'],a['F1@25'],a['F1@50']]);bb=np.mean([b['macro_f1_4'],b['edit'],b['F1@25'],b['F1@50']])
   else:aa=a.get(key);bb=b.get(key)
   z[key+'_delta']=float(aa-bb) if aa is not None and bb is not None else None
  rows.append(z);pair_rows.append(z)
 sm=dict(comparison=f'{method}_minus_uniform_common1fps',videos=len(rows))
 for key in ('accuracy','macro_f1','edit','F1@10','F1@25','F1@50','actual_k','primary_aggregate'):
  vals=[z[key+'_delta'] for z in rows if z[key+'_delta'] is not None];wins=sum(v>0 for v in vals);losses=sum(v<0 for v in vals);sm[key]=dict(n=len(vals),mean_delta=float(np.mean(vals)) if vals else None,wins=wins,losses=losses,ties=len(vals)-wins-losses)
 pair_summary.append(sm)
for name,obj in [('metrics.json',metrics),('per_video.json',per_video),('instances.json',instances),('pair_deltas.json',pair_rows),('pair_summary.json',pair_summary)]:atomic_json(out/name,obj,exclusive=False)
protocol=dict(split=args.split,mapping=MAP,primary='Known annotated timeline accuracy; Macro-F1 over fixed four mapped target classes; Edit; segmental F1@10/25/50',instance='Same-class maximum-cardinality IoU25 one-to-one matching',pairing='Per-video descriptive paired deltas; no significance claim',limitation='Phase 6 and 9 map to class 3; predictions are not proof of surgical operation semantics')
atomic_json(out/'protocol.json',protocol,exclusive=False)
print('EVALUATION',out,flush=True)
for m in metrics:print(json.dumps({k:v for k,v in m.items() if k not in ('per_class','confusion')}),flush=True)
