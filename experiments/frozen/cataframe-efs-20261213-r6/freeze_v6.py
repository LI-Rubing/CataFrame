#!/usr/bin/env python3
"""Hash the v6 code/config and, after CPU selection, the frozen selections."""
import argparse,hashlib,json,pathlib,sys,time
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,atomic_json
ap=argparse.ArgumentParser();ap.add_argument('--split',choices=('val','test'),required=True);args=ap.parse_args()
files=['METHOD_SPEC.md','PROTOCOL.json','methods.py','select_v6.py','audit_v6.py','common.py','inference_worker.py','evaluate.py',f'manifests/{"val10_manifest.json" if args.split=="val" else "test91_manifest.json"}']
src={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}
d,_=manifest(args.split);vids=[int(v['video_id']) for v in d['videos'] if v.get('split',args.split)==args.split];sel={};missing=[]
for vid in vids:
 p=ROOT/'selections'/f'efs_uniform_event_anchors_guarded__{args.split}__vid{vid}.json'
 if p.exists():sel[str(vid)]=hashlib.sha256(p.read_bytes()).hexdigest()
 else:missing.append(vid)
if missing:raise RuntimeError(f'selections missing: {missing}')
audit=json.loads((ROOT/'events'/f'{args.split.upper()}_V6_SELECTION_AUDIT.json').read_text())
if not audit['all_pass']:raise RuntimeError('selection audit did not pass')
obj=dict(version='efs_uniform_event_anchors_guarded_v6',split=args.split,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
 source_hashes=src,selection_hashes=sel,selection_audit=dict(all_pass=True,videos=audit['videos'],sha256=hashlib.sha256((ROOT/'events'/f'{args.split.upper()}_V6_SELECTION_AUDIT.json').read_bytes()).hexdigest()),
 model='Qwen3-VL-32B-Instruct',dtype='bfloat16',prompt_version='whole_video_rel4_v2_20261212',
 processor=dict(actual_resolution=[256,192],do_resize=False,do_sample_frames=False,min_pixels=4096,max_pixels=50176),
 decoding='greedy do_sample=false max_new_tokens=4096',selection_reads_gt=False,downstream_scores_used_for_selection=False,
 frozen_before_split_inference=True,accepted_on_val='pending' if args.split=='val' else True)
atomic_json(ROOT/'events'/f'{args.split.upper()}_V6_FREEZE.json',obj,exclusive=False)
print(json.dumps({'split':args.split,'selections':len(sel),'output':str(ROOT/'events'/f'{args.split.upper()}_V6_FREEZE.json')}))
