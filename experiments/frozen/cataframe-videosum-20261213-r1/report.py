import argparse,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from common import atomic_json,manifest
ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['val','test'],required=True);args=ap.parse_args();split=args.split
n=sum(v.get('split',split)==split for v in manifest(split)[1].values());ev=sorted((ROOT/'evaluations').glob(split+'_*'))[-1]
metrics=json.loads((ev/'metrics.json').read_text());assert len(metrics)==4 and all(r['completed']==r['expected']==n for r in metrics)
out=ROOT/'reports'/split;out.mkdir(exist_ok=True,parents=True);checks=[];costs=[]
methods=['uniform_common1fps','videosum_inception','videosum_uid','videosum_scda'];by={r['method']:r for r in metrics};rows=[by[m] for m in methods]
for r in rows:r.pop('primary_aggregate',None)
allowed={'method','split','video_id','k_budget','actual_k','frame_indices','timestamps_sec','oracle_diagnostic','selection_read_gt'}
for p in sorted((ROOT/'results').glob(f'videosum_*__{split}__*/attempt_*/prediction.json')):
 r=json.loads(p.read_text());ad=p.parent;s=json.loads((ad/'selection.json').read_text());a=json.loads((ad/'interface_audit.json').read_text());vid=r['video_id'];idx=s['frame_indices']
 u=json.loads((ROOT/'results'/f'uniform_common1fps__{split}__vid{vid}'/'attempt_01/prediction.json').read_text())
 ch=dict(method=r['method'],video_id=vid,selection_minimal=set(s)<=allowed,unique_exact_k=len(idx)==len(set(idx))==s['actual_k']==u['actual_k_used'],sorted_true_frames=idx==sorted(idx),timestamps=a['original_frame_timestamps_sec']==s['timestamps_sec'],grid=a['video_grid_thw']==[[len(idx)//2,12,16]],
  pairs=a['temporal_pairs']==[idx[i:i+2] for i in range(0,len(idx),2)],prompt=r['full_prompt']==u['full_prompt'],model=r['model']==u['model'] and r['dtype']==u['dtype'],no_gt=r['read_gt'] is False)
 assert all(v for k,v in ch.items() if k not in ['method','video_id']),ch
 checks.append(ch)
 f=json.loads((ROOT/'feature_cache'/f'{split}_vid_{vid}'/'FEATURES_READY.json').read_text());c=json.loads((ROOT/'audit'/f"{r['method']}__{split}__vid{vid}.json").read_text())
 costs.append(dict(method=r['method'],video_id=vid,shared_feature_sec=f['feature_sec'],cluster_sec=c['sec'],gen_sec=r['gen_sec'],inference_total_sec=r['total_sec'],actual_k=r['actual_k_used'],n_iter=c['n_iter'],max_gap_sec=c['max_gap_sec']))
assert len(checks)==3*n
atomic_json(out/'ACTUAL_INPUT_AUDIT.json',dict(all_pass=True,rows=checks),exclusive=False)
atomic_json(out/'selection_costs.json',costs,exclusive=False)
atomic_json(out/'main.json',rows,exclusive=False)
fields=['method','completed','mean_k','accuracy','macro_f1','F1@25','F1@50','edit','F1@10','mean_gen_sec']
with (out/'main.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
pair=json.loads((ev/'pair_deltas.json').read_text())
for r in pair:r.pop('primary_aggregate_delta',None)
with (out/'paired.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(pair[0]));w.writeheader();w.writerows(pair)
freeze=json.loads((ROOT/'events/FREEZE.json').read_text());assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h for f,h in freeze['source_hashes'].items())
atomic_json(out/'SELECTION_FREEZE.json',dict(source_freeze=freeze,weights=json.loads((ROOT/'events/WEIGHTS_READY.json').read_text()),selection_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'selections').glob(f'*__{split}__*.json')}),exclusive=False)
lines=[f'# VideoSum official v0.0.8: {split}{n}','','Same common candidate pool and actual per-video K as Uniform. Exact official FID weights; released feature/descriptor/clustering code. Adaptations: shared pool and individual true-time frames instead of native ffmpeg extraction/storyboard rendering. No weighted composite ranking.','','| Method | N | Actual K | Acc | Macro-F1 | F1@25 | F1@50 | Edit | F1@10 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append('| '+r['method']+f" | {n} | {r['mean_k']:.2f} | "+' | '.join(f'{100*r[k]:.2f}' for k in ['accuracy','macro_f1','F1@25','F1@50','edit','F1@10'])+' |')
lines+=['',f'Raw metrics/per-video/instances: {ev}','',f'{3*n} new predictions, {n} exactly audited Uniform reuses. Official time selection equals reused Uniform on the common pool. All pair/input checks passed.','', 'SCDA uses cosine distance/alternate in released code, despite the paper shorthand L2/k-medoids description. Inception uses squared L2/PAM; UID uses univariate Wasserstein/PAM. Time smoothing0,seed0 for all, no val/test score-dependent selection.','', 'Cost breakdown in selection_costs.json: feature extraction shared across methods, clustering separate, model initialization and download excluded. Pairwise per-video deltas in paired.csv differ from pooled main-table deltas. GT is read only in the offline evaluator. Temporal pair spans can differ across methods; do not call this a pure visual causal experiment.','', 'Reproduction: python -I prepare.py; formal shepherd run -- python -I coordinator.py; python -I evaluate.py --split '+split+'; python -I report.py --split '+split+'. See METHOD_SPEC.md for versions and caveats.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
