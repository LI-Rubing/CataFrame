"""Read-only source analysis of existing val10; CPU only, never imports torch."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import csv,json,hashlib,math,time,collections,pathlib,re,sys
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image,ImageDraw,ImageFont
R=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-rel4-32b-20261212')
OLD=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212')
OUT=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-val10-evidence-analysis-20261212-r1')
OUT.mkdir(exist_ok=False)
cv2.setNumThreads(2)
METHODS=['uniform0.25fps','uniform0.5fps','uniform1fps','ktv_stage1','maxinfo_fast','qca_hf_blip','focus_blip_hf','blip_topk_hf','medr_reimpl','surg_adaptive','dafs_upstream']
CORE=['uniform0.25fps','ktv_stage1','qca_hf_blip']
MAP={3:1,5:2,6:3,9:3,8:4}
PALETTE=['#a8a8a8','#4595c6','#ee9842','#4baf79','#a773b5']
manifest=json.load(open(R/'manifest.json'));videos={x['video_id']:x for x in manifest['videos'] if x['split']=='val'}
assert len(videos)==10
ANN=pathlib.Path('@@CATAFRAME_ANNOTATIONS@@')
gt=collections.defaultdict(list)
for x in csv.DictReader(ANN.open()):
 vid=int(x['video_id'])
 if vid in videos:
  fps=videos[vid]['fps'];s=int(x['start_frame']);e=int(x['end_frame'])+1;ph=int(x['phase_id'])
  gt[vid].append(dict(original_phase=ph,class_id=MAP.get(ph,0),start=s/fps,end=e/fps,start_frame=s,end_frame=e,phase_name=x['phase_name']))
for vid in gt:gt[vid].sort(key=lambda x:x['start'])

def dump(name,obj):
 with (OUT/name).open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
def csvout(name,rows):
 if not rows:return
 with (OUT/name).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
  for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
def runs(arr):
 changes=np.r_[0,np.flatnonzero(arr[1:]!=arr[:-1])+1,len(arr)]
 return [(int(arr[a]),int(a),int(b)) for a,b in zip(changes[:-1],changes[1:]) if arr[a]>0]
def iou(a,b):return max(0,min(a[1],b[1])-max(a[0],b[0]))/(max(a[1],b[1])-min(a[0],b[0]))

records={};sources=[];method_video=[];instances=[];boundaryrows=[];candidate_rows=[];spatial=[];feature_pairs=[];change_stats=[];score_rows=[];cache={};source_payload=[]
for vid,v in videos.items():
 d=OLD/'exported_1fps_jpegs'/f'vid_{vid}';meta=json.load(open(d/'meta.json'));ts=np.array(meta['frame_timestamps_sec']);idx=np.array(meta['frame_indices']);n=len(ts);fps=v['fps'];T=v['duration_sec']
 assert meta['native_total_frames']==v['n_frames'] and abs(meta['native_fps']-fps)<1e-8
 orig=np.full(v['n_frames'],-1,dtype=int)
 for a in gt[vid]:orig[a['start_frame']:a['end_frame']]=a['original_phase']
 lab=orig[idx];mapped=np.array([MAP.get(int(a),0) if a>=0 else -1 for a in lab]);bounds=np.array(sorted(set(a['start'] for a in gt[vid][1:])))
 near=np.min(abs(ts[:,None]-bounds),axis=1) if len(bounds) else np.full(n,np.inf)
 gray=[];sharp=[];glare=[];image_shapes=[]
 for i in range(n):
  im=cv2.imread(str(d/f'{i:04d}.jpg'));assert im is not None
  image_shapes.append(im.shape[:2]);g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);gray.append(cv2.resize(g,(96,72),interpolation=cv2.INTER_AREA).astype(np.float32)/255)
  h,w=g.shape;center=g[h//8:7*h//8,w//8:7*w//8]
  sharp.append(float(cv2.Laplacian(center,cv2.CV_32F).var()));glare.append(float(np.mean(g>=245)))
 gray=np.array(gray);delta=np.abs(np.diff(gray,axis=0));global_change=np.r_[0,delta.mean(axis=(1,2))]
 # 12 equal-area tiles: concentration proxy, not medically annotated instrument ROI.
 tiles=np.array([delta[:,y:y+24,x:x+24].mean(axis=(1,2)) for y in range(0,72,24) for x in range(0,96,24)]).T
 concentration=np.r_[np.nan,tiles.max(axis=1)/(tiles.sum(axis=1)+1e-12)]
 demean=gray-gray.mean(axis=(1,2),keepdims=True);texture=np.r_[0,np.abs(np.diff(demean,axis=0)).mean(axis=(1,2))]
 dark=(gray<8/255);static_dark_frac=float(np.mean(dark.mean(axis=0)>=.95))
 spatial.append(dict(video_id=vid,candidate_count=n,static_dark_pixel_fraction=static_dark_frac,median_adjacent_pixel_mae=float(np.median(global_change[1:])),p90_adjacent_pixel_mae=float(np.quantile(global_change[1:],.9)),median_top_tile_change_share=float(np.nanmedian(concentration)),median_glare_fraction=float(np.median(glare))))
 feats={}
 for name,file in [('dino','dinov2.npy'),('clip','clip_l14_336.npy')]:
  p=R/'feature_cache'/f'vid_{vid}'/file
  if p.exists():
   f=np.load(p).astype(np.float32);assert len(f)==n;f/=np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-12);feats[name]=f
   sim=np.clip(f@f.T,-1,1);eligible=(abs(ts[:,None]-ts[None,:])>=30)&(near[:,None]>=5)&(near[None,:]>=5)&(lab[:,None]>0)&(lab[None,:]>0)
   mask=np.where(eligible,sim,-2);nn=mask.argmax(axis=1);ok=mask[np.arange(n),nn]>-1
   rng=np.random.default_rng(42+vid);random_nn=np.array([rng.choice(np.flatnonzero(eligible[i])) if ok[i] else i for i in range(n)])
   for i in np.flatnonzero(ok):
    j=int(nn[i]);b=int(random_nn[i]);feature_pairs.append(dict(video_id=vid,encoder=name,frame_i=int(i),frame_j=j,time_i=float(ts[i]),time_j=float(ts[j]),similarity=float(sim[i,j]),phase_i=int(lab[i]),phase_j=int(lab[j]),class_i=int(mapped[i]),class_j=int(mapped[j]),same_original_phase=bool(lab[i]==lab[j]),same_rel4_class=bool(mapped[i]==mapped[j]),random_same_original_phase=bool(lab[i]==lab[b]),time_separation=float(abs(ts[i]-ts[j]))))
  else:print('MISSING_FEATURE',vid,name,flush=True)
 signals={'pixel_mae':global_change,'brightness_centered_mae':texture}
 for name,f in feats.items():signals[name+'_adjacent_cosine_distance']=np.r_[0,1-(f[1:]*f[:-1]).sum(axis=1)]
 for name,sig in signals.items():
  top=np.argsort(sig[1:])[-max(1,round((n-1)*.1)):]+1;valid=np.arange(1,n)
  change_stats.append(dict(video_id=vid,signal=name,n_pairs=n-1,top_count=len(top),top_near_gt_boundary_count=int(np.sum(near[top]<=3)),all_near_gt_boundary_count=int(np.sum(near[valid]<=3)),top_boundary_fraction=float(np.mean(near[top]<=3)),all_boundary_fraction=float(np.mean(near[valid]<=3))))
 for i in range(n):candidate_rows.append(dict(video_id=vid,pool_position=i,time_sec=float(ts[i]),source_frame_index=int(idx[i]),original_phase=int(lab[i]),class_id=int(mapped[i]),nearest_gt_boundary_sec=float(near[i]),pixel_mae=float(global_change[i]),brightness_centered_mae=float(texture[i]),sharpness=sharp[i],glare_fraction=glare[i],top_tile_change_share=float(concentration[i]) if i else None,**{name:float(sig[i]) for name,sig in signals.items() if name not in ['pixel_mae','brightness_centered_mae']}))
 cache[vid]=dict(v=v,folder=d,meta=meta,ts=ts,idx=idx,orig=orig,lab=lab,near=near,signals=signals,sharp=np.array(sharp),glare=np.array(glare),feats=feats)
 for method in METHODS:
  pred_paths=sorted((R/'results/val'/method/f'video_{vid}').glob('attempt_*/prediction.json'));p=pred_paths[-1];rec=json.load(open(p));records[method,vid]=rec;source_payload.append(rec)
  sources.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),method=method,video_id=vid))
  sel=np.array(rec['sampling']['frame_timestamps_sec']);used_idx=np.array(rec['sampling']['frame_indices']);assert len(sel)==len(set(used_idx))
  pred=np.zeros(v['n_frames'],dtype=int)
  for z in rec['segments']:pred[max(0,round(z['start_sec']*fps)):min(len(pred),round(z['end_sec']*fps))]=z['phase_id']
  gr=[a for a in gt[vid] if a['class_id']];pr=[dict(class_id=c,start=s/fps,end=e/fps) for c,s,e in runs(pred)]
  mat=np.array([[iou((g['start'],g['end']),(z['start'],z['end'])) if g['class_id']==z['class_id'] else 0 for z in pr] for g in gr]).reshape(len(gr),len(pr))
  matched={}
  if mat.size:
   rr,cc=linear_sum_assignment(-((mat>=.25).astype(float)*10000+mat))
   matched={int(a):int(b) for a,b in zip(rr,cc) if mat[a,b]>=.25}
  seen=set();seen_orig=set()
  pool_positions=np.argmin(abs(sel[:,None]-ts[None,:]),axis=1);nearest_error=abs(sel-ts[pool_positions]);counts16=np.histogram(sel,bins=np.linspace(0,T,17))[0];probs=counts16/counts16.sum();entropy=-np.sum(probs[probs>0]*np.log(probs[probs>0]))/np.log(16)
  known=orig>0;gmap=np.array([MAP.get(int(a),0) for a in orig]);bg=known&(gmap==0);fpbg=int(np.sum(pred[bg]>0))
  method_video.append(dict(method=method,video_id=vid,actual_k=len(sel),target_k=rec['target_k'],input_tokens=rec['input_tokens'],max_gap_sec=float(np.diff(np.r_[0,sel,T]).max()),median_gap_sec=float(np.median(np.diff(sel))),normalized_16bin_entropy=float(entropy),max_16bin_share=float(probs.max()),background_fp_frames=fpbg,background_frames=int(bg.sum()),selected_target_count=int(np.sum([MAP.get(int(orig[j]),0)>0 for j in used_idx])),selected_known_background_count=int(np.sum([orig[j]>0 and MAP.get(int(orig[j]),0)==0 for j in used_idx])),candidate_nearest_time_error_mean_sec=float(nearest_error.mean()),candidate_nearest_time_error_max_sec=float(nearest_error.max()),mean_selected_pixel_change_proxy=float(global_change[pool_positions].mean()),mean_selected_sharpness_proxy=float(np.mean(np.array(sharp)[pool_positions])),mean_selected_glare_proxy=float(np.mean(np.array(glare)[pool_positions])),cache_proxy_note='Nearest 1fps JPEG, not exact selected pixels unless index matches',source=str(p)))
  for gi,g in enumerate(gr):
   c=g['class_id'];s=g['start'];e=g['end'];rep=c in seen;rep_orig=g['original_phase'] in seen_orig;seen.add(c);seen_orig.add(g['original_phase']);picked=sel[(sel>=s)&(sel<e)];cand=np.flatnonzero((ts>=s)&(ts<e));j=matched.get(gi);best_j=int(mat[gi].argmax()) if mat.shape[1] and mat[gi].max()>0 else None;best=pr[best_j] if best_j is not None else None
   hist=np.bincount(pred[g['start_frame']:g['end_frame']],minlength=5);dominant=int(hist.argmax());same_sec=float(hist[c]/fps)
   d={}
   for tag,t in [('start',s),('end',e)]:
    left=sel[sel<t];right=sel[sel>=t]
    dl=float(t-left[-1]) if len(left) else None;dr=float(right[0]-t) if len(right) else None
    d[tag+'_left_evidence_distance_sec']=dl;d[tag+'_right_evidence_distance_sec']=dr;d[tag+'_bracket_width_sec']=dl+dr if dl is not None and dr is not None else None
   flags=[]
   if not len(picked):flags.append('zero_selected_in_gt')
   if same_sec==0:flags.append('no_same_class_prediction_overlap')
   if dominant not in [0,c]:flags.append('dominant_wrong_class')
   if dominant==0:flags.append('dominant_prediction_gap')
   if best and mat[gi,best_j]<.25:flags.append('same_class_overlap_below_iou25')
   if best and (best['end']-best['start'])/(e-s)>2:flags.append('best_same_class_prediction_over_2x_gt_duration')
   if j is None and best and mat[gi,best_j]>=.25:flags.append('one_to_one_matching_competition')
   for pj,z in enumerate(pr):
    others=[k for k,h in enumerate(gr) if h['class_id']==c and k!=gi and max(0,min(z['end'],h['end'])-max(z['start'],h['start']))/(h['end']-h['start'])>=.25]
    if z['class_id']==c and max(0,min(z['end'],e)-max(z['start'],s))/(e-s)>=.25 and others:flags.append('prediction_spans_multiple_same_class_gt_instances');break
   row=dict(method=method,video_id=vid,gt_instance=gi,original_phase=g['original_phase'],class_id=c,start_sec=s,end_sec=e,duration_sec=e-s,repeated_rel4=rep,repeated_original_phase=rep_orig,candidate_frames=len(cand),selected_unique_frames=len(picked),selected_times=picked.tolist(),match_iou25=j is not None,best_same_class_iou=float(mat[gi,best_j]) if best else 0,best_pred_start=best['start'] if best else None,best_pred_end=best['end'] if best else None,dominant_pred_class=dominant,same_class_prediction_fraction=same_sec/(e-s),flags=flags,**d)
   instances.append(row)
   if method=='focus_blip_hf':
    details=rec['selection_details'];scored=np.array(details.get('scored_indices',[]),dtype=int);scored_in=np.intersect1d(scored,cand)
    score_rows.append(dict(method=method,video_id=vid,gt_instance=gi,class_id=c,candidate_count=len(cand),selected_count=len(picked),scored_candidate_count=len(scored_in),mean_observed_score=float(np.mean([details['scores'][details['scored_indices'].index(int(i))] for i in scored_in])) if len(scored_in) else None,unscored_instance=len(scored_in)==0))
  # all mapped GT instance categories included above; no production GT-conditioned selection.
 print('CPU_ANALYZED',vid,'pool',n,'records',len(records),flush=True)

csvout('method_video_audit.csv',method_video);csvout('gt_instance_audit.csv',instances);csvout('candidate_pixel_feature_statistics.csv',candidate_rows);csvout('spatial_proxy_by_video.csv',spatial);csvout('nonlocal_feature_neighbors.csv',feature_pairs);csvout('change_boundary_statistics.csv',change_stats);csvout('focus_scoring_coverage.csv',score_rows)
dump('source_records_val_only.json',source_payload);dump('source_sha256.json',sources);dump('val_manifest.json',dict(videos=list(videos.values())));dump('gt_val_only.json',dict(gt))

# Read existing metrics, select val groups only, never analyze test records.
oldmetrics=json.load(open(R/'evaluation_20261212T221014Z/metrics.json'));metrics=[x for x in oldmetrics if x['split']=='val'];dump('metrics_val_only.json',metrics)
oldpv=json.load(open(R/'evaluation_20261212T221014Z/per_video.json'));pv=[x for x in oldpv if x['split']=='val'];dump('per_video_val_only.json',pv)
by={(x['method'],x['video_id']):x for x in pv};summary=[];bins=[]
for method in METHODS:
 rows=[x for x in instances if x['method']==method];mv=[x for x in method_video if x['method']==method];metric=next(x for x in metrics if x['method']==method)
 covered=[x for x in rows if x['selected_unique_frames']>0]
 summary.append(dict(method=method,video_count=len(mv),mean_k=float(np.mean([x['actual_k'] for x in mv])),macro_f1=metric['macro_f1_4'],f1_50=metric['F1@50'],zero_selected_instances=sum(x['selected_unique_frames']==0 for x in rows),gt_instances=len(rows),covered_but_unmatched=sum(not x['match_iou25'] for x in covered),covered_instances=len(covered),mean_max_gap_sec=float(np.mean([x['max_gap_sec'] for x in mv])),max_gap_sec=max(x['max_gap_sec'] for x in mv),mean_16bin_entropy=float(np.mean([x['normalized_16bin_entropy'] for x in mv])),no_same_class_overlap=sum('no_same_class_prediction_overlap' in x['flags'] for x in rows),dominant_wrong_class=sum('dominant_wrong_class' in x['flags'] for x in rows),oversized_best_same_class_prediction=sum('best_same_class_prediction_over_2x_gt_duration' in x['flags'] for x in rows),repeated_rel4_gt=sum(x['repeated_rel4'] for x in rows),repeated_rel4_match=sum(x['repeated_rel4'] and x['match_iou25'] for x in rows),repeated_original_gt=sum(x['repeated_original_phase'] for x in rows),repeated_original_match=sum(x['repeated_original_phase'] and x['match_iou25'] for x in rows)))
 for c in [1,2,3,4]:
  for rep in [False,True]:
   for lo,hi in [(0,30),(30,60),(60,float('inf'))]:
    s=[x for x in rows if x['class_id']==c and x['repeated_rel4']==rep and lo<=x['duration_sec']<hi]
    if s:bins.append(dict(method=method,class_id=c,repeated_rel4=rep,duration_bin=f'[{lo},{hi})',n=len(s),zero_selected=sum(x['selected_unique_frames']==0 for x in s),matched=sum(x['match_iou25'] for x in s)))
csvout('method_summary.csv',summary);csvout('class_duration_repeat_strata.csv',bins)

# Cross-method complementarity is diagnostic, NOT a deployable oracle.
complement=[]
for vid in videos:
 for x in [z for z in instances if z['method']==CORE[0] and z['video_id']==vid]:
  group=[z for z in instances if z['video_id']==vid and z['gt_instance']==x['gt_instance'] and z['method'] in CORE]
  complement.append(dict(video_id=vid,gt_instance=x['gt_instance'],class_id=x['class_id'],start_sec=x['start_sec'],end_sec=x['end_sec'],matched_methods=[z['method'] for z in group if z['match_iou25']],zero_selected_methods=[z['method'] for z in group if z['selected_unique_frames']==0],all_three_failed=not any(z['match_iou25'] for z in group)))
csvout('cross_method_instance_complementarity.csv',complement)

# Figures: all val videos aligned, no subset chosen by score.
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(10,1,figsize=(14,18),constrained_layout=True)
for ax,(vid,v) in zip(axes,videos.items()):
 for a in gt[vid]:ax.broken_barh([(a['start'],a['end']-a['start'])],(4,.65),facecolors=PALETTE[a['class_id']],alpha=.9)
 for y,method in zip([3,2,1],CORE):
  rec=records[method,vid]
  for s in rec['segments']:ax.broken_barh([(s['start_sec'],s['end_sec']-s['start_sec'])],(y,.45),facecolors=PALETTE[s['phase_id']])
  ax.vlines(rec['sampling']['frame_timestamps_sec'],y+.50,y+.72,color='black',linewidth=.35)
 ax.set_xlim(0,v['duration_sec']);ax.set_ylim(.8,4.9);ax.set_yticks([4.3,3.25,2.25,1.25],['GT','Uniform .25','DINO cluster','QCA-HF']);ax.set_title(f'Val video {vid} | selected-frame ticks above predictions',loc='left');ax.set_xlabel('Original video time (seconds)')
fig.legend(handles=[Patch(color=PALETTE[i],label=n) for i,n in enumerate(['Annotated non-target','Rhexis','Phaco','I/A incl. OVD','IOL'])],loc='outside upper center',ncol=5)
fig.savefig(OUT/'all_val10_aligned_timelines.png',dpi=150);fig.savefig(OUT/'all_val10_aligned_timelines.pdf');plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
for method in METHODS:
 s=next(x for x in summary if x['method']==method);axes[0].scatter(s['mean_k'],s['macro_f1']*100);axes[0].annotate(method,(s['mean_k'],s['macro_f1']*100),fontsize=7)
axes[0].set(xlabel='Mean actual frames',ylabel='Val pooled Macro-F1 (%)')
small=[x for x in summary if x['method'] in ['uniform0.25fps','ktv_stage1','qca_hf_blip','focus_blip_hf']]
xx=np.arange(len(small));axes[1].bar(xx,[x['zero_selected_instances'] for x in small],label='No selected frame');axes[1].bar(xx,[x['covered_but_unmatched'] for x in small],bottom=[x['zero_selected_instances'] for x in small],label='Selected, unmatched IoU25');axes[1].set_xticks(xx,[x['method'] for x in small],rotation=35,ha='right');axes[1].set(ylabel='GT instances (54 total)');axes[1].legend(fontsize=7)
for method in ['uniform0.25fps','ktv_stage1','qca_hf_blip','focus_blip_hf']:
 s=[x for x in method_video if x['method']==method];axes[2].plot(range(10),[x['max_gap_sec'] for x in s],marker='o',label=method)
axes[2].set_xticks(range(10),[str(v) for v in videos],rotation=45);axes[2].set(xlabel='Validation video',ylabel='Maximum input time gap (s)');axes[2].legend(fontsize=7)
fig.savefig(OUT/'val_budget_coverage_gaps.png',dpi=160);plt.close(fig)

# Feature-neighbor contact sheets: strongest nonlocal cross-GT candidates; stage != operation.
(OUT/'contact_sheets').mkdir();pair_cases=[]
for encoder in ['dino','clip']:
 eligible=[x for x in feature_pairs if x['encoder']==encoder and x['class_i']!=x['class_j'] and x['class_i']>0 and x['class_j']>0]
 used=set();picked=[]
 for x in sorted(eligible,key=lambda z:-z['similarity']):
  key=x['video_id']
  if key in used:continue
  used.add(key);picked.append(x)
  if len(picked)==4:break
 if not picked:continue
 sheet=Image.new('RGB',(1000,len(picked)*230),'white');dr=ImageDraw.Draw(sheet)
 for row,x in enumerate(picked):
  for col,k in enumerate(['frame_i','frame_j']):
   im=Image.open(cache[x['video_id']]['folder']/f"{x[k]:04d}.jpg").convert('RGB');im.thumbnail((460,185));sheet.paste(im,(col*500+20,row*230+40));dr.text((col*500+20,row*230+8),f"vid {x['video_id']} | {x['time_i' if col==0 else 'time_j']:.2f}s | original phase {x['phase_i' if col==0 else 'phase_j']}",fill='black')
  dr.text((20,row*230+220),f"{encoder} cosine={x['similarity']:.4f}; GT class differs; >=30s apart, >=5s from phase boundaries",fill='black');pair_cases.append(x)
 sheet.save(OUT/'contact_sheets'/f'{encoder}_similar_appearance_different_gt.png')
dump('feature_pair_visual_cases.json',pair_cases)

# Independent of prediction: top pixel changes vs top DINO changes for a fixed video order.
for vid in list(videos)[:3]:
 c=cache[vid];selected=[]
 for name in ['pixel_mae','dino_adjacent_cosine_distance']:
  sig=c['signals'][name];order=np.argsort(sig)[::-1];inds=[]
  for i in order:
   if i==0 or any(abs(c['ts'][i]-c['ts'][j])<5 for j in inds):continue
   inds.append(int(i))
   if len(inds)==2:break
  for i in inds:selected.append((name,i))
 sheet=Image.new('RGB',(1000,230*len(selected)),'white');dr=ImageDraw.Draw(sheet)
 for row,(name,i) in enumerate(selected):
  for col,j in enumerate([i-1,i]):
   im=Image.open(c['folder']/f'{j:04d}.jpg').convert('RGB');im.thumbnail((460,185));sheet.paste(im,(col*500+20,row*230+35));dr.text((col*500+20,row*230+5),f"{name}: video {vid}, t={c['ts'][j]:.2f}, original GT phase={c['lab'][j]}",fill='black')
  dr.text((20,row*230+220),f"Nearest original-phase boundary={c['near'][i]:.2f}s; stage boundary is only a proxy, not operation annotation",fill='black')
 sheet.save(OUT/'contact_sheets'/f'video_{vid}_high_change_pairs.png')

# Case frames around predeclared examples, all cached nearest-source timestamps recorded.
case_specs=[(288,516.72,559.56),(295,88.36,137.0)]
for vid,s,e in case_specs:
 c=cache[vid];targets=[s-3,s+2,(s+e)/2,e-2,e+3];positions=[int(np.argmin(abs(c['ts']-t))) for t in targets];sheet=Image.new('RGB',(1500,270),'white');dr=ImageDraw.Draw(sheet)
 for col,j in enumerate(positions):
  im=Image.open(c['folder']/f'{j:04d}.jpg').convert('RGB');im.thumbnail((290,218));sheet.paste(im,(col*300+5,35));dr.text((col*300+5,5),f"vid {vid}, t={c['ts'][j]:.2f}, GT phase={c['lab'][j]}",fill='black')
 sheet.save(OUT/'contact_sheets'/f'video_{vid}_failure_context.png')

# Summary JSON for immediate inspection.
feature_summary=[]
for enc in ['dino','clip']:
 z=[x for x in feature_pairs if x['encoder']==enc]
 feature_summary.append(dict(encoder=enc,n=len(z),same_original_phase=sum(x['same_original_phase'] for x in z),same_original_phase_fraction=float(np.mean([x['same_original_phase'] for x in z])),random_same_original_phase_fraction=float(np.mean([x['random_same_original_phase'] for x in z])),different_rel4_class=sum(x['class_i']!=x['class_j'] for x in z),note='Frame-weighted and duration-confounded; neighborhood proxy, not operation label'))
change_summary=[]
for sig in sorted(set(x['signal'] for x in change_stats)):
 z=[x for x in change_stats if x['signal']==sig];tc=sum(x['top_count'] for x in z);bc=sum(x['top_near_gt_boundary_count'] for x in z);ac=sum(x['all_near_gt_boundary_count'] for x in z);an=sum(x['n_pairs'] for x in z)
 change_summary.append(dict(signal=sig,top_n=tc,top_near_boundary=bc,top_fraction=bc/tc,all_n=an,all_near_boundary=ac,baseline_fraction=ac/an,note='Top 10% within each video; GT boundary +/-3s; descriptive only'))
key=dict(scope='val10 only; 110 existing records; no GPU inference, no new feature model calls, no new selection',methods=summary,spatial_by_video=spatial,feature_neighbors=feature_summary,change_boundary=change_summary,core_complementarity=dict(n=len(complement),all_three_failed=sum(x['all_three_failed'] for x in complement),at_least_one_matched=sum(bool(x['matched_methods']) for x in complement)),focus_zero_selection=[x for x in score_rows if x['selected_count']==0],source_data_gaps=['No human instrument/operation annotations; GT phase differences do not prove operation differences.','No stored KTV cluster assignments/centers; feature neighbors do not establish actual cluster merges.','QCA stores quota per segment, but not full framewise multi-option relevance traces; cached scores are class-averaged.','MEDR stores event counts, not complete event membership/signal traces.','Candidate JPEG pixel/feature proxies do not exactly equal all final selected decoded frames; nearest-time errors reported.','DAFS uses a different candidate pool.','Prior non-target prompt/source visual alignment concerns remain; no semantic causality claim.','No deletion/replacement forward experiment in this CPU-only pass.'])
dump('SUMMARY.json',key)
provenance=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),python=sys.version,script_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),gt_csv_sha256=hashlib.sha256(ANN.read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256((R/'manifest.json').read_bytes()).hexdigest(),gt_source=str(ANN),read_only_inputs=True,output_dir=str(OUT),cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'])
dump('PROVENANCE.json',provenance)
print('CPU_ANALYSIS_COMPLETE',OUT,flush=True)
print(json.dumps(dict(methods=summary,feature_neighbors=feature_summary,change_boundary=change_summary,complementarity=key['core_complementarity']),ensure_ascii=False),flush=True)
