#!/usr/bin/env python3
import pathlib,sys,json,csv,hashlib,time,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,atomic_json,MAP
ap=argparse.ArgumentParser();ap.add_argument('--split',required=True,choices=['val','test']);args=ap.parse_args();split=args.split;n=10 if split=='val' else 91
e=sorted((ROOT/'evaluations').glob(f'{split}_*/metrics.json'))[-1].parent
metrics=json.loads((e/'metrics.json').read_text());per=json.loads((e/'per_video.json').read_text());inst=json.loads((e/'instances.json').read_text());methods=['uniform_common1fps','coverage_tree','boundary_tree'];by={(r['method'],r['video_id']):r for r in per}
assert set(r['method'] for r in metrics)==set(methods) and all(r['completed']==r['expected']==n for r in metrics)
out=ROOT/'reports'/split;out.mkdir(exist_ok=True);freeze=json.loads((ROOT/'events/FREEZE.json').read_text());sa=[a for a in json.loads((ROOT/'audit/SELECTION_AUDIT.json').read_text()) if a['split']==split]
for f,h in freeze['source_hashes'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f
for f,h in freeze['selection_hashes'].items():assert hashlib.sha256((ROOT/'selections'/f).read_bytes()).hexdigest()==h,f
vids=sorted({r['video_id'] for r in per});checks=[];preds={}
for method in methods:
 for vid in vids:
  p=next((ROOT/'results').glob(f'{method}__{split}__vid{vid}/attempt_*/prediction.json'));r=json.loads(p.read_text());a=json.loads((p.parent/'interface_audit.json').read_text());preds[method,vid]=r
  if method=='uniform_common1fps':continue
  sp=ROOT/'selections'/f'{method}__{split}__vid{vid}.json';s=json.loads(sp.read_text());idx=s['frame_indices'];ts=s['timestamps_sec']
  c=dict(frames_exact=r['sampling']['frame_indices']==idx,timestamps_exact=a['original_frame_timestamps_sec']==ts,pairs_exact=a['temporal_pairs']==[idx[i:i+2] for i in range(0,len(idx),2)],grid_exact=a['video_grid_thw']==[[len(idx)//2,12,16]],timestamp_tokens=a['actual_timestamp_tokens_sec']==[round((ts[i]+ts[i+1])/2,1) for i in range(0,len(ts),2)],unique_sorted=len(idx)==len(set(idx))==s['k_budget'] and idx==sorted(idx),same_k_as_uniform=r['actual_k_used']==by['uniform_common1fps',vid]['actual_k'],no_gt=r['read_gt'] is False,selection_hash=r['selection_sha256']==hashlib.sha256(sp.read_bytes()).hexdigest(),minimal=set(s)<=set(['schema_version','method','split','video_id','k_budget','actual_k','frame_indices','timestamps_sec','oracle_diagnostic','selection_read_gt']))
  assert all(c.values()),(method,vid,c);checks.append(dict(method=method,video_id=vid,checks=c))
atomic_json(ROOT/'audit'/f'ACTUAL_INPUT_{split}.json',dict(all_pass=True,jobs=2*n,rows=checks),exclusive=False)
rows=[];boundary=[]
for method in methods:
 r=dict(next(x for x in metrics if x['method']==method));ps=[preds[method,vid] for vid in vids];own=[x for x in inst if x['method']==method];aa=[a for a in sa if a['method']==method]
 r.update(mean_input_tokens=float(np.mean([p['input_tokens'] for p in ps])),mean_total_sec=float(np.mean([p['total_sec'] for p in ps])),mean_cached_selection_sec=float(np.mean([a['selection_sec'] for a in aa])) if aa else 0.,mean_actual_max_gap_sec=float(np.mean([a['max_gap_sec'] for a in aa])) if aa else None,mean_selected_change=float(np.mean([a['selected_change_mean'] for a in aa])) if aa else None,instances_with_evidence=sum(x['selected_unique_frames']>0 for x in own),mean_predicted_segments=float(np.mean([len(p['segments']) for p in ps])),max_predicted_segments=max(len(p['segments']) for p in ps))
 r.pop('primary_aggregate',None)
 errs=[]
 for x in own:
  sel=np.asarray(preds[method,x['video_id']]['sampling']['frame_timestamps_sec'])
  for edge in ['start_sec','end_sec']:
   d=float(np.min(abs(sel-x[edge])));errs.append(d);boundary.append(dict(method=method,video_id=x['video_id'],gt_instance=x['gt_instance'],class_id=x['class_id'],endpoint=edge,time_sec=x[edge],nearest_selected_distance_sec=d))
 r.update(gt_endpoint_count=len(errs),gt_endpoints_with_evidence_within2sec=sum(x<=2 for x in errs),gt_endpoints_with_evidence_within5sec=sum(x<=5 for x in errs),mean_nearest_gt_endpoint_distance_sec=float(np.mean(errs)))
 rows.append(r)
atomic_json(out/'main.json',rows,exclusive=False);atomic_json(out/'boundary_proxy.json',boundary,exclusive=False)
mainkeys=['method','completed','mean_k','accuracy','macro_f1','F1@25','F1@50','mean_gen_sec','mean_total_sec','mean_cached_selection_sec','mean_input_tokens']
with (out/'main.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=mainkeys,extrasaction='ignore');w.writeheader();w.writerows(rows)
pairrows=[];summ=[];keys={'accuracy':'accuracy_known_timeline','macro_f1':'macro_f1_4','edit':'edit','F1@10':'F1@10','F1@25':'F1@25','F1@50':'F1@50'}
for cand,ref in [('boundary_tree','uniform_common1fps'),('coverage_tree','uniform_common1fps'),('boundary_tree','coverage_tree')]:
 own=[]
 for vid in vids:
  a,b=by[cand,vid],by[ref,vid];z=dict(candidate=cand,reference=ref,video_id=vid,actual_k=a['actual_k'])
  for k,key in keys.items():z[k+'_delta']=a[key]-b[key]
  pairrows.append(z);own.append(z)
 s=dict(candidate=cand,reference=ref,videos=n)
 for k in keys:
  d=np.asarray([x[k+'_delta'] for x in own]);s[k]=dict(mean_delta=float(d.mean()),wins=int((d>1e-12).sum()),losses=int((d< -1e-12).sum()),ties=int((abs(d)<=1e-12).sum()))
 summ.append(s)
with (out/'paired.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=pairrows[0]);w.writeheader();w.writerows(pairrows)
atomic_json(out/'paired_summary.json',summ,exclusive=False)
# Class-aware segment matching comes from the existing evaluator. GT proximity
# above is only an offline time-position proxy, never a semantic boundary label.
labels=['Uniform','Coverage + Tree','Coverage + change-biased Tree'];fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained');x=np.arange(4)
for i,r in enumerate(rows):axes[0].bar(x+(i-1)*.25,[100*r[k] for k in ['accuracy','macro_f1','F1@25','F1@50']],width=.25,label=labels[i])
axes[0].set_xticks(x,['Acc','Macro-F1','F1@25','F1@50']);axes[0].set_ylabel('Score (%)');axes[0].legend(fontsize=7);axes[0].grid(axis='y',alpha=.2)
for i,r in enumerate(rows):axes[1].bar(i,100*r['gt_endpoints_with_evidence_within2sec']/r['gt_endpoint_count'])
axes[1].set_xticks(range(3),labels,rotation=12,fontsize=8);axes[1].set_ylabel('GT endpoints with a selected frame within2s (%)');axes[1].set_title('Offline GT time-position proxy only');fig.suptitle(f'{split}{n}: identical per-video K; no composite score');fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
# Select cases by F1@25 delta only, disclose numeric selection, plus known failure case.
delta={vid:by['boundary_tree',vid]['F1@25']-by['uniform_common1fps',vid]['F1@25'] for vid in vids};known=921 if split=='val' else 270;cases=list(dict.fromkeys([max(delta,key=delta.get),min(delta,key=delta.get),known]));cases=[v for v in cases if v in vids];gt={v:[] for v in cases}
for ann in csv.DictReader(open('@@CATAFRAME_ANNOTATIONS@@')):
 vid=int(ann['video_id'])
 if vid in gt:gt[vid].append((int(ann['start_frame'])/25,(int(ann['end_frame'])+1)/25,MAP.get(int(ann['phase_id']),0)))
colors=['#ddd','#4e79a7','#f28e2b','#59a14f','#e15759'];fig,axes=plt.subplots(len(cases),1,figsize=(14,2.9*len(cases)),layout='constrained');axes=np.atleast_1d(axes)
for ax,vid in zip(axes,cases):
 for y,method in enumerate(methods[::-1]):
  p=preds[method,vid]
  for s in p['segments']:ax.broken_barh([(s['start_sec'],s['end_sec']-s['start_sec'])],(y-.28,.56),facecolors=colors[int(s['phase_id'])],edgecolors='white')
  for t in p['sampling']['frame_timestamps_sec']:ax.plot([t,t],[y-.39,y-.31],color='black',linewidth=.4)
 for a,b,c in gt[vid]:ax.broken_barh([(a,b-a)],(2.72,.56),facecolors=colors[c],edgecolors='white')
 ax.set_yticks(range(4),['Boundary Tree','Coverage Tree','Uniform','GT mapped']);ax.set_xlim(0,p['sampling']['duration_sec']);ax.set_ylim(-.5,3.5);ax.set_title(f'vid{vid}, boundary vs Uniform F1@25 delta {100*delta[vid]:+.2f}pp');ax.set_xlabel('True time (seconds); ticks are actual frames');ax.grid(axis='x',alpha=.15)
fig.suptitle('Numerically selected best/worst F1@25 cases plus prior oscillation case');fig.savefig(out/'timelines.png',dpi=170);plt.close(fig)
lines=[f'# Coverage and visual-change-biased Tree: {split}{n}','',f'Raw evaluation `{e}`. All{2*n} new predictions and{n} exactly audited Uniform reuses complete. Sources and selections fixed before any new val/test prediction.','', '| Method | N | Mean actual K | Acc | Macro-F1 | F1@25 | F1@50 | Gen s | Job total s | Cached selection s |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"| {r['method']} | {n} | {r['mean_k']:.2f} | "+' | '.join(f'{100*r[k]:.2f}' for k in ['accuracy','macro_f1','F1@25','F1@50'])+f" | {r['mean_gen_sec']:.2f} | {r['mean_total_sec']:.2f} | {r['mean_cached_selection_sec']:.3f} |")
lines+=['','No weighted composite is used for ranking. Main results and auxiliary metrics remain separate. Paired per-video means in paired_summary.json are distinct from pooled differences.','', '| Method | Edit | F1@10 | Matched instances IoU25 | Instances with evidence | GT endpoints within2s | Mean nearest endpoint distance s | Mean / max predicted segments |','|---|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"| {r['method']} | {100*r['edit']:.2f} | {100*r['F1@10']:.2f} | {r['matched_instances']}/{r['gt_instances']} | {r['instances_with_evidence']}/{r['gt_instances']} | {r['gt_endpoints_with_evidence_within2sec']}/{r['gt_endpoint_count']} | {r['mean_nearest_gt_endpoint_distance_sec']:.2f} | {r['mean_predicted_segments']:.2f} / {r['max_predicted_segments']} |")
lines+=['','Boundary proximity uses GT only offline and does not prove surgical semantic change, useful evidence or causality. Rel4 merges original6/9; unknown annotations are excluded from frame Acc, non-target0 segments excluded from sequence metrics. Protected anchors are actual original Uniform pairs. Flexible pairs retain actual members/span/timestamps after sorting; the two arms may select different timestamps.','', 'No new feature extraction in this cached run. Selection cost excludes cold DINO cost; baseline inference costs were reused from another cohort. No end-to-end speedup claim.','', 'All20 val and182 test selections were frozen before new inference. Test91 had previous exposure; no new test-dependent tuning. All raw metrics, including historical aggregate fields in the evaluator, are retained for compatibility but are not used to pick a winner.','', 'Artifacts: main.csv/json; paired.csv and paired_summary.json; boundary_proxy.json; comparison.png; timelines.png; ../../audit/ACTUAL_INPUT_*.json; ../../events/FREEZE.json; ../../trees/, ../../selections/, ../../results/; ../../evaluations/.','', f'Commands: python -I selector.py; one formal shepherd run -- python -I coordinator.py; python -I evaluate.py --split {split}; python -I report.py --split {split}.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
atomic_json(ROOT/'events'/f'EVALUATION_COMPLETE_{split}.json',dict(time=time.time(),split=split,new=2*n,reused=n,input_audit_pass=True,parse_errors={r['method']:r['parse_errors'] for r in rows}),exclusive=False)
for r in rows:print(json.dumps({k:r[k] for k in mainkeys}),flush=True)
print('REPORT_COMPLETE',split,flush=True)
