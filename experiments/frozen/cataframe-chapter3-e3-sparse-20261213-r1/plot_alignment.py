#!/usr/bin/env python3
"""Create per-video and combined GT/input/prediction alignment plots after evaluation."""
import csv,glob,json,pathlib,collections
import matplotlib.pyplot as plt
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
eval_dir=pathlib.Path(sorted(glob.glob(str(HERE/'evaluations/sparse_e3_*')))[-1])
out=HERE/'reports/alignments';out.mkdir(parents=True,exist_ok=True)
videos={v['video_id']:v for v in json.loads((HERE/'manifests/val10_manifest.json').read_text())['videos']}
gt_all=json.loads((HERE/'audit/gt_all_annotated_intervals.json').read_text())
records={}
for p in sorted((HERE/'baseline_reused').glob('vid_*/prediction.json')):
 r=json.loads(p.read_text());records[(r['video_id'],r['method'])]=r
for p in sorted((HERE/'results').glob('*/attempt_*/prediction.json')):
 r=json.loads(p.read_text());records[(r['video_id'],r['method'])]=r
methods=[('E2 uniform','nested_uniform_0p0625fps'),('visual pair','sparse_same_stage_visual'),('control pair','sparse_same_stage_control')]
colors=['#ececec','#d95f5f','#4c78a8','#59a14f']
def raster(segments,n,fps):
 a=np.zeros(n,dtype=int)
 for s in segments:
  a[max(0,int(round(s['start_sec']*fps))):min(n,int(round(s['end_sec']*fps)))]=int(s['phase_id'])
 return a
def plot_video(vid,ax=None):
 v=videos[vid];n=v['n_frames'];fps=v['fps'];own=ax is None
 if own:fig,ax=plt.subplots(figsize=(13,2.7))
 gt=np.zeros(n,dtype=int)
 for s in gt_all[str(vid)]:gt[s['start_frame']:s['end_frame']]=s['class_id']
 rows=[('GT',gt)]
 for label,m in methods:rows.append((label,raster(records[(vid,m)]['segments'],n,fps)))
 for y,(label,arr) in enumerate(rows):ax.imshow(arr[None,:],aspect='auto',interpolation='nearest',extent=[0,v['duration_sec'],y-.4,y+.4],cmap=plt.matplotlib.colors.ListedColormap(colors),vmin=0,vmax=4)
 ax.set_yticks(range(len(rows)));ax.set_yticklabels([x[0] for x in rows]);ax.set_xlim(0,v['duration_sec']);ax.set_xlabel('seconds');ax.set_title(f'video {vid}: sparse E3 alignment',loc='left',fontsize=10)
 if own:fig.tight_layout();fig.savefig(out/f'video_{vid}.png',dpi=180);fig.savefig(out/f'video_{vid}.pdf');plt.close(fig)
for vid in sorted(videos):plot_video(vid)
fig,axs=plt.subplots(5,2,figsize=(18,15),sharex=False)
for ax,vid in zip(axs.flat,sorted(videos)):plot_video(vid,ax)
fig.tight_layout();fig.savefig(out/'all_val10_E3_alignment.png',dpi=180);fig.savefig(out/'all_val10_E3_alignment.pdf');plt.close(fig)
print(out)
