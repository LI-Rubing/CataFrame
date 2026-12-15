import sys,pathlib,json,time
import numpy as np
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from common import manifest,atomic_json
from tree_selector import pool_patch
from transition_signal import change_signal
rows=[]
for v in manifest('val')[0]['videos']:
 vid=int(v['video_id']);d=pathlib.Path(f'@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache/val_vid_{vid}');p=np.load(d/'dino_patch.npy',mmap_mode='r');pp=pool_patch(p);z=change_signal(pp);q=np.quantile(z['raw'][z['raw']>0],.9);top=np.flatnonzero(z['raw']>=q)
 row=dict(video_id=vid,shape=list(p.shape),pooled_shape=list(pp.shape),finite=bool(np.isfinite(pp).all()),nonzero=int((z['raw']>0).sum()),q90=float(q),top_count=len(top),translation_gain_median=float(np.median(z['translation_gain'][top])),translation_gain_q90=float(np.quantile(z['translation_gain'][top],.9)),top_shift_sensitive_fraction=float(np.mean(z['translation_gain'][top]>.02)),top_positions=top.tolist());rows.append(row);print(json.dumps(row),flush=True)
 atomic_json(R/'audit'/f'feature_signal_vid{vid}.json',{k:x.tolist() for k,x in z.items()},exclusive=False)
atomic_json(R/'audit/FEATURE_AUDIT.json',rows,exclusive=False)
