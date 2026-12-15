import argparse,csv,json,sys,hashlib
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import atomic_json
ap=argparse.ArgumentParser();ap.add_argument('--split',default='val');args=ap.parse_args()
e=sorted((ROOT/'evaluations').glob(args.split+'_*'))[-1]
metrics=json.loads((e/'metrics.json').read_text());per=json.loads((e/'per_video.json').read_text())
assert len(metrics)==2 and all(r['completed']==r['expected']==10 for r in metrics)
out=ROOT/'reports'/args.split;out.mkdir(exist_ok=True,parents=True)
checks=[];cost=[];semantics=[]
allowed={'method','split','video_id','k_budget','actual_k','frame_indices','timestamps_sec','oracle_diagnostic','selection_read_gt'}
for p in sorted((ROOT/'results').glob('prism_official_qwen_fixedk__val__*/attempt_*/prediction.json')):
 r=json.loads(p.read_text());ad=p.parent;s=json.loads((ad/'selection.json').read_text());a=json.loads((ad/'interface_audit.json').read_text());vid=r['video_id']
 idx=s['frame_indices'];u=json.loads((ROOT/'results'/f'uniform_common1fps__val__vid{vid}'/'attempt_01/prediction.json').read_text())
 check=dict(video_id=vid,minimal_selection=set(s)<=allowed,exact_k=len(idx)==len(set(idx))==s['actual_k']==u['actual_k_used'],sorted_true_indices=idx==sorted(idx),
  timestamps=a['original_frame_timestamps_sec']==s['timestamps_sec'],grid=a['video_grid_thw']==[[len(idx)//2,12,16]],
  paired_input=a['temporal_pairs']==[idx[i:i+2] for i in range(0,len(idx),2)],prompt_identical=r['full_prompt']==u['full_prompt'],read_gt=r['read_gt'] is False,
  model_identical=r['model']==u['model'] and r['dtype']==u['dtype'])
 assert all(v for k,v in check.items() if k!='video_id'),check
 checks.append(check)
 f=ROOT/'feature_cache'/f'val_vid_{vid}';natural=json.loads((f/'READY.json').read_text());feat=json.loads((f/'FEATURES_READY.json').read_text())
 detail=json.loads((ROOT/'audit'/f'val_vid_{vid}.json').read_text())
 cosine=np.asarray(detail['score_details']['cosine']);best=cosine.max(axis=1) if cosine.ndim==2 and cosine.shape[1] else np.asarray([])
 semantics.append(dict(video_id=vid,filtered_count=len(detail['stage1']['filtered_numbers']),adaptive_count=len(detail['stage1']['adaptive_numbers']),valid_label_count=natural['labels'],official_normalized_pass_count=natural['natural_semantic_k'],raw_cosine_point9_pass_count=int((best>=.9).sum()),raw_cosine_best_min=float(best.min()) if len(best) else None,raw_cosine_best_median=float(np.median(best)) if len(best) else None,raw_cosine_best_max=float(best.max()) if len(best) else None))
 cost.append(dict(video_id=vid,feature_sec=feat['sec'],resume_stage_sec=natural['sec'],cold_label_sec=None,dynamic_label_calls=3*len(detail['labels']),gen_sec=r['gen_sec'],actual_k=len(idx),natural_semantic_k=natural['natural_semantic_k'],labels=natural['labels'],selected_unanchored=natural['selected_unanchored'],note='Resume wall time excludes previously cached label generation and model loading; do not interpret as cold selector cost.'))
assert len(checks)==10
atomic_json(out/'ACTUAL_INPUT_AUDIT.json',dict(all_pass=True,rows=checks),exclusive=False)
atomic_json(out/'selection_costs.json',cost,exclusive=False)
atomic_json(out/'SEMANTIC_SCORE_AUDIT.json',semantics,exclusive=False)
freeze=json.loads((ROOT/'events/FREEZE.json').read_text());effective=freeze['source_hashes'].copy()
fix=json.loads((ROOT/'events/API_FIX_01.json').read_text());effective['prism_worker.py']=fix['source_sha256']
assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in effective.items())
atomic_json(out/'EFFECTIVE_SOURCE_FREEZE.json',dict(original_freeze=freeze,api_fix=fix,effective_source_hashes=effective,selection_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'selections').glob('*.json')}),exclusive=False)
fields=['method','mean_k','accuracy','macro_f1','F1@25','F1@50','edit','F1@10','mean_gen_sec']
with (out/'main.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(metrics)
atomic_json(out/'main.json',metrics,exclusive=False)
pair=json.loads((e/'pair_deltas.json').read_text())
if pair:
 with (out/'paired.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(pair[0]));w.writeheader();w.writerows(pair)
lines=['# PRISM official-code adaptation: val10','','No composite ranking. Approx125-frame target; actual budget checked per video. This uses Qwen32B-generated labels and official dense frame scores, not the original end-to-end captioning protocol.','','| Method | K | Acc | Macro-F1 | F1@25 | F1@50 | Edit | F1@10 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for r in metrics:lines.append('| '+r['method']+' | '+f"{r['mean_k']:.2f}"+' | '+' | '.join(f'{100*r[k]:.2f}' for k in ['accuracy','macro_f1','F1@25','F1@50','edit','F1@10'])+' |')
lines+=['',f'Raw metrics and per-video/instance outputs: {e}','', 'Selection timing and natural K: ../../feature_cache/val_vid_*/READY.json. All labels, score channels, actual cosine matrices and selection diagnostics: ../../audit/val_vid_*.json. Raw predictions and interface audits: ../../results/.','', 'Official threshold uses image-wise min-max scaled similarities; it is not literal cosine0.9 or verified semantic confidence. FixedK can include unanchored frames. See METHOD_SPEC.md. No PRISM test91 inference started in this initial implementation run.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines),flush=True)
