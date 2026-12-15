#!/usr/bin/env python3
import csv,glob,json,pathlib
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parent;ed=pathlib.Path(sorted(glob.glob(str(R/'evaluations/sparse_e3_*')))[-1]);build={r['video_id']:r for r in json.load(open(R/'audit/SPARSE_BUILD_RECORD.json'))['records']}
metrics={r['method']:r for r in json.load(open(ed/'metrics.json'))};pairs={r['comparison']:r for r in json.load(open(ed/'pair_summary.json'))};pv=list(csv.DictReader(open(ed/'per_video.csv')));d={(int(r['video_id']),r['method']):r for r in pv}
rows=[]
for v in sorted(build):
 b=d[(v,'e2_uniform_0p0625fps')];a=d[(v,'sparse_same_stage_visual')];c=d[(v,'sparse_same_stage_control')];x=build[v]
 rows.append({'video_id':v,'k':x['k'],'audit_only_class_id':x['class_id'],'target_pair_rank':x['target_pair_rank'],'replacement_ratio':x['replacement_ratio'],'legal_window_sec':x['legal_window_sec'],'similarity_contrast':x['visual_pair']['visual_similarity']-x['control_pair']['visual_similarity'],'time_residual_sec':x['time_match_abs_sec'],'span_residual_sec':x['span_match_abs_sec'],'quality_residual':x['quality_match_abs'],'baseline_accuracy':float(b['accuracy']),'visual_accuracy':float(a['accuracy']),'control_accuracy':float(c['accuracy']),'baseline_macro_f1':float(b['macro_f1']),'visual_macro_f1':float(a['macro_f1']),'control_macro_f1':float(c['macro_f1']),'visual_minus_baseline_accuracy':float(a['accuracy'])-float(b['accuracy']),'control_minus_baseline_accuracy':float(c['accuracy'])-float(b['accuracy']),'visual_minus_control_accuracy':float(a['accuracy'])-float(c['accuracy']),'visual_minus_baseline_macro_f1':float(a['macro_f1'])-float(b['macro_f1']),'control_minus_baseline_macro_f1':float(c['macro_f1'])-float(b['macro_f1']),'visual_minus_control_macro_f1':float(a['macro_f1'])-float(c['macro_f1']),'baseline_matched_instances':int(b['matched_instances']),'visual_matched_instances':int(a['matched_instances']),'control_matched_instances':int(c['matched_instances'])})
with open(R/'reports/E3_sparse_case_deltas.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary={'status':'completed_numeric_perturbation_pilot','jobs_completed':20,'baseline_reused':10,'jobs_failed':0,'metrics':metrics,'paired':pairs,'selection_bias':{'class_counts':{str(k):sum(r['class_id']==k for r in build.values()) for k in range(1,5)},'videos_for_class_generalization':'none'},'claim':'A four-frame sparse perturbation changes outputs; direction is not stable. No semantic or causal conclusion.','result_path':str(ed)}
(R/'RESULT_SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
methods=['e2_uniform_0p0625fps','sparse_same_stage_visual','sparse_same_stage_control'];labels=['E2 Uniform','Visual pair','Control pair']
fig,axs=plt.subplots(1,3,figsize=(13,4))
for ax,metric in zip(axs,['accuracy','macro_f1','F1@50']):
 vals=[100*metrics[m][metric] for m in methods];bars=ax.bar(labels,vals,color=['#9e9e9e','#d65f5f','#4c78a8']);ax.set_title(metric);ax.set_ylim(0,max(vals)*1.25+5);ax.tick_params(axis='x',rotation=15)
 for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,v,f'{v:.2f}',ha='center',va='bottom',fontsize=9)
fig.tight_layout();fig.savefig(R/'reports/E3_sparse_metrics.png',dpi=200);fig.savefig(R/'reports/E3_sparse_metrics.pdf');plt.close(fig)
print(ed)
