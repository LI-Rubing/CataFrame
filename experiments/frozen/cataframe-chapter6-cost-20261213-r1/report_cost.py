#!/usr/bin/env python3
import csv, json, pathlib, statistics, collections
R=pathlib.Path(__file__).resolve().parent
rows_dir=R/'events/cost_rows'
rows=[json.loads(p.read_text()) for p in sorted(rows_dir.glob('row_*.json'))]
bases={x['video_id']:x for x in (json.loads(p.read_text()) for p in sorted(rows_dir.glob('base_*.json')))}
hardware=[json.loads(p.read_text()) for p in sorted((R/'events').glob('hardware_gpu*.json'))]
dino_loads=[json.loads(p.read_text()) for p in sorted((R/'events').glob('dino_load_gpu*.json'))]
vlm_loads=[json.loads(p.read_text()) for p in sorted((R/'events').glob('model_load_gpu*.json'))]
assert len(rows)==120 and len(bases)==10 and len(hardware)==8 and len(dino_loads)==8 and len(vlm_loads)==8
fields=sorted(set().union(*(r.keys() for r in rows)))
with (R/'reports/cost_per_video.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
# Summary by method/rate and cold/warm.
summary=[]
for state in ['warm','cold']:
  for method in ['uniform','ours']:
    for rate in [0.25,0.125]:
      rr=[r for r in rows if r['method']==method and r['rate_fps']==rate]
      def m(k): return statistics.mean(float(r[k]) for r in rr) if rr else None
      def mx(k): return max(float(r[k]) for r in rr) if rr else None
      summary.append(dict(
        state=state, method=method, rate_fps=rate, videos=len({r['video_id'] for r in rr}), repetitions_per_video=3,
        actual_k=m('actual_k'), candidate_count=m('candidate_count'), dense_backbone_count=m('dense_backbone_count'),
        pool_decode_sec=m('pool_decode_sec'), dino_extract_sec=m('dino_extract_sec'), selection_sec=m('selection_sec'),
        feature_load_sec=m('feature_load_sec'), patch_pool_sec=m('patch_pool_sec'), distance_sec=m('distance_sec'), tree_sec=m('tree_sec'),
        vlm_decode_sec=m('vlm_decode_sec'), processor_sec=m('processor_sec'), generation_sec=m('generation_sec'),
        inference_total_sec=m('inference_total_sec'),
        end_to_end_sec=m('warm_end_to_end_sec' if state=='warm' else 'cold_end_to_end_sec'),
        peak_gib=mx('peak_gib'), input_tokens=m('input_tokens'), output_tokens=m('output_tokens'),
        parse_errors=sum(bool(r['parse_error']) for r in rr), invalid_segments=sum(int(r['invalid_segments']) for r in rr)
      ))
with (R/'reports/cost_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
# Compact table for report.
def fmt(x): return '' if x is None else f'{x:.3f}'
def pct(x): return '' if x is None else f'{100*x:.2f}'
lines=[]
lines.append('# CataFrame Chapter 6 cost audit (val10)')
lines.append('')
lines.append('## Scope')
lines.append('')
lines.append('- Split: val10. No test91 predictions were rerun.')
lines.append('- Model: Qwen3-VL-32B-Instruct BF16, greedy, max new tokens 4096, 256×192, real timestamps.')
lines.append('- Candidate pool: frozen approximately 1 fps pool, maximum 1024.')
lines.append('- Dense backbone: fixed `min(pool,4*K0)` from the 0.25 fps budget, then even `rint-linspace`; reported as actual mean.')
lines.append('- Budgets: 0.25 and 0.125 fps equivalent unique K.')
lines.append('- Warm feature state: DINO features already cached; cold feature state includes 1fps pool decode plus DINO extraction.')
lines.append('- Cold feature extraction was measured once per video; warm selection/inference was repeated 3 times per method/budget/video.')
lines.append('- Model loading is recorded separately and is not included in per-video end-to-end timings.')
lines.append('- Current frozen architecture decodes the 1fps pool for cold feature extraction and decodes selected frames again for VLM inference; both are included in cold end-to-end.')
lines.append('- Uniform does not use DINO features; its DINO extraction cost is 0.')
lines.append('')
lines.append('## Mean cost summary')
lines.append('')
lines.append('| State | Method | Budget | Mean K | Pool decode | DINO extract | Selection | VLM decode | Processor | Generation | End-to-end | Peak GiB |')
lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for r in summary:
  lines.append(f"| {r['state']} | {r['method']} | {r['rate_fps']} | {r['actual_k']:.2f} | {fmt(r['pool_decode_sec'])} | {fmt(r['dino_extract_sec'])} | {fmt(r['selection_sec'])} | {fmt(r['vlm_decode_sec'])} | {fmt(r['processor_sec'])} | {fmt(r['generation_sec'])} | {fmt(r['end_to_end_sec'])} | {r['peak_gib']:.2f} |")
lines.append('')
lines.append('## Timing boundaries and cache state')
lines.append('')
lines.append('- `pool_decode_sec`: decode and resize the full approximately 1fps candidate pool from the source video. Cold state only.')
lines.append('- `dino_extract_sec`: DINO processor + forward over the full candidate pool. Cold Ours state only; Uniform is 0.')
lines.append('- `selection_sec`: cached DINO feature load, patch pooling, distance, and Tree selection for Ours; Uniform is 0.')
lines.append('- `vlm_decode_sec`, `processor_sec`, `generation_sec`: selected-frame decode, Qwen processor, and 32B generation.')
lines.append('- `warm_end_to_end_sec`: cached-feature selection + selected-frame VLM inference.')
lines.append('- `cold_end_to_end_sec`: 1fps pool decode + DINO extraction (Ours only) + cached-feature selection + selected-frame VLM inference.')
lines.append('- Model load is excluded from the end-to-end rows and reported below.')
lines.append('')
lines.append('## Existing evidence audited')
lines.append('')
lines.append('- Existing val10 feature-cache READY records contain mixed DINO+BLIP2 elapsed timings, not a clean Ours/Uniform cold DINO cost; retained as context only.')
lines.append('- Existing transition/coverage cost CSVs contain selected-frame decode, processor, generation, job total, and peak memory, but not cold DINO extraction or a clean warm/cold feature split; retained as context only.')
lines.append('- Because no existing record isolated cold DINO extraction for the frozen Ours/Uniform flow, this run measured it directly on val10.')
lines.append('')
lines.append('## 0.25 vs 0.125 budget comparison')
lines.append('')
lines.append('| Method | State | Mean K | End-to-end 0.25 | End-to-end 0.125 | Δ (0.125 − 0.25) |')
lines.append('|---|---|---:|---:|---:|---:|')
for method in ['uniform','ours']:
  for state in ['warm','cold']:
    a=next(r for r in summary if r['method']==method and r['state']==state and r['rate_fps']==0.25)
    b=next(r for r in summary if r['method']==method and r['state']==state and r['rate_fps']==0.125)
    lines.append(f"| {method} | {state} | {a['actual_k']:.2f} / {b['actual_k']:.2f} | {a['end_to_end_sec']:.3f} | {b['end_to_end_sec']:.3f} | {b['end_to_end_sec']-a['end_to_end_sec']:.3f} |")
lines.append('')
lines.append('Cost is not monotonic in K: Ours at 0.125 fps has fewer input frames but longer generated outputs, so its mean generation time is higher than 0.25 fps in this val10 measurement.')
lines.append('')
lines.append('## Model load and hardware')
lines.append('')
dino_mean=statistics.mean(x['load_sec'] for x in dino_loads)
vlm_mean=statistics.mean(x['load_sec'] for x in vlm_loads)
lines.append(f'- DINO model load: mean {dino_mean:.3f}s over 8 workers; not included in per-video timings.')
lines.append(f'- Qwen3-VL-32B model load: mean {vlm_mean:.3f}s over 8 workers; not included in per-video timings.')
lines.append(f'- Hardware: {hardware[0]["device_name"]}, {hardware[0]["total_memory_gib"]:.2f} GiB per GPU, CUDA {hardware[0]["cuda_version"]}, torch {hardware[0]["torch_version"]}.')
lines.append(f'- Worker/GPU count: 8. Warm repetitions: 3. Cold feature repetitions: 1.')
lines.append(f'- Parse errors: {sum(bool(r["parse_error"]) for r in rows)}; invalid segments: {sum(int(r["invalid_segments"]) for r in rows)}.')
lines.append('')
lines.append('## Files')
lines.append('')
lines.append('- `reports/cost_per_video.csv`: 120 per-video warm rows with cold end-to-end field.')
lines.append('- `reports/cost_summary.csv`: 8 summary rows split by cold/warm state, method, and budget.')
lines.append('- `events/cost_rows/base_*.json`: 10 cold feature extraction records.')
lines.append('- `events/hardware_gpu*.json`, `events/dino_load_gpu*.json`, `events/model_load_gpu*.json`: hardware and model load records.')
lines.append('')
(R/'COST_AUDIT.md').write_text('\n'.join(lines)+'\n')
(R/'reports/COST_AUDIT.md').write_text('\n'.join(lines)+'\n')
print('COST_REPORT_COMPLETE',len(rows),len(summary))
