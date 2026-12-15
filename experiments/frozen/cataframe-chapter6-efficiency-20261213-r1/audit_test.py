#!/usr/bin/env python3
"""Post-inference actual input/protocol audit; does not choose frames."""
import json, pathlib, sys, hashlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT, manifest, atomic_json, legacy_modules, MODEL
rows=[]; failures=[]
vmap=manifest('test')[1]
for jp in sorted((ROOT/'jobs').glob('*.json')):
    j=json.loads(jp.read_text()); jid=j['job_id']; vid=int(j['video_id'])
    found=list((ROOT/'results'/jid).glob('attempt_*/prediction.json'))
    errors=list((ROOT/'results'/jid).glob('attempt_*/error.json'))
    if not found:
        failures.append(dict(job_id=jid, video_id=vid, method=j['method'], kind='missing_prediction', attempts=sorted(str(x) for x in (ROOT/'results'/jid).glob('attempt_*'))))
        continue
    p=sorted(found)[-1]; r=json.loads(p.read_text()); s=json.loads(pathlib.Path(j['selection_path']).read_text()); v=vmap[vid]
    ia=json.loads((p.parent/'interface_audit.json').read_text()) if (p.parent/'interface_audit.json').exists() else {}
    checks=dict(
        split=r.get('split')=='test', method=r.get('method')==j['method'], video=int(r['video_id'])==vid,
        actual_k=r.get('actual_k_used')==s['actual_k'], unique_sorted=len(s['frame_indices'])==len(set(s['frame_indices']))==s['actual_k'] and s['frame_indices']==sorted(s['frame_indices']),
        ordered_frames=r.get('sampling',{}).get('frame_indices')==s['frame_indices'],
        real_timestamps=[round(x,12) for x in s['timestamps_sec']]==[round(x,12) for x in r.get('sampling',{}).get('frame_timestamps_sec',[])],
        model=r.get('model')==MODEL, dtype=r.get('dtype')=='bfloat16', resize=r.get('do_resize') is False,
        resolution=ia.get('processor_resolution')==[256,192], grid=ia.get('video_grid_thw')==[[s['actual_k']//2,12,16]],
        prompt=r.get('full_prompt')==legacy_modules()[0]['build_prompt'](v['duration_sec']), greedy=r.get('do_sample_frames') is False,
        selection_hash=hashlib.sha256(pathlib.Path(j['selection_path']).read_bytes()).hexdigest()==r.get('selection_sha256'),
        read_gt=r.get('read_gt') is False)
    rows.append(dict(job_id=jid, video_id=vid, method=j['method'], source=str(p), checks=checks, all_pass=all(checks.values())))
    if not all(checks.values()): failures.append(dict(job_id=jid, video_id=vid, method=j['method'], kind='protocol_mismatch', checks=checks, source=str(p)))
    for e in errors:
        failures.append(dict(job_id=jid, video_id=vid, method=j['method'], kind='failed_attempt', source=str(e), error=json.loads(e.read_text()) if e.suffix=='.json' else e.read_text(errors='replace')))
atomic_json(ROOT/'audit/ACTUAL_INPUT_AUDIT.json', dict(all_pass=all(x['all_pass'] for x in rows), rows=rows), exclusive=False)
atomic_json(ROOT/'reports/FAILURE_RECORD.json', dict(failures=failures, count=len(failures)), exclusive=False)
print('ACTUAL_INPUT_AUDIT',len(rows),'pass',all(x['all_pass'] for x in rows),'failures',len(failures),flush=True)
assert all(x['all_pass'] for x in rows)
