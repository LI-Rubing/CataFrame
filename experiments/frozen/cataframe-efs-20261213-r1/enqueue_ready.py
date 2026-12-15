#!/usr/bin/env python3
import argparse,json,pathlib,sys
sys.path.insert(0,'@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1')
from common import ROOT,manifest,atomic_json
ap=argparse.ArgumentParser();ap.add_argument('--split',choices=('val','test'),default='val');args=ap.parse_args();split=args.split
d,vmap=manifest(split);target=[v for v in d['videos'] if v.get('split',split)==split]
methods=(('uniform_common1fps','efs_paper','efs_local_loss','efs_local_shuffled') if split=='test' else ('efs_paper','efs_local_loss','efs_local_shuffled'));created=[]
for v in target:
 vid=int(v['video_id'])
 for method in methods:
  sp=ROOT/'selections'/f'{method}__{split}__vid{vid}.json'
  if not sp.exists():continue
  j=dict(job_id=f'{method}__{split}__vid{vid}',phase=f'infer_{split}',split=split,video_id=vid,method=method,selection_path=str(sp))
  jp=ROOT/'jobs'/f'infer__{split}__{method}__vid{vid}.json'
  if not jp.exists():atomic_json(jp,j);created.append(str(jp))
print(json.dumps({'created':len(created),'job_files':len(list((ROOT/'jobs').glob(f'infer__{split}__*.json'))) }))
