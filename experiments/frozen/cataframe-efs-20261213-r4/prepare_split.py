#!/usr/bin/env python3
import argparse,json,pathlib,shutil,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,target_k,atomic_json
ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['val','test'],required=True);args=ap.parse_args()
d,vmap=manifest(args.split); videos=[v for v in d['videos'] if v.get('split',args.split)==args.split]
for v in videos:
    vid=int(v['video_id']);job=dict(job_id=f'feature__{args.split}__vid{vid}',phase=f'features_{args.split}',split=args.split,video_id=vid,target_k=target_k(v['duration_sec']))
    p=ROOT/'jobs'/f'{job["job_id"]}.json'
    if not p.exists():atomic_json(p,job)
print(json.dumps({'split':args.split,'videos':len(videos),'feature_jobs':len(videos),'target_k_mean':sum(target_k(v['duration_sec']) for v in videos)/len(videos)}))
