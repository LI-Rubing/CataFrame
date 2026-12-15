#!/usr/bin/env python3
import pathlib,json,csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,MAP
r={x['method']:x for x in json.loads((ROOT/'reports/main.json').read_text())}
fig,ax=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
for a,key,title in zip(ax,['primary_aggregate','macro_f1','edit'],['Primary aggregate','Macro-F1','Edit']):
 for names,label,c,marker in [(['uniform50','uniform75','uniform_common1fps'],'Standard Uniform','#777777','o'),(['uniform_pair50','uniform_pair75','uniform_common1fps'],'Uniform pair thinning','#e39436','s'),(['tree50','tree75','uniform_common1fps'],'Uniform + pair tree','#2066a8','D')]:
  a.plot([r[x]['mean_k'] for x in names],[100*r[x][key] for x in names],marker=marker,color=c,label=label)
 a.set_title(title);a.set_xlabel('Mean actual frames / video');a.set_ylabel('Score (%)');a.grid(alpha=.2)
ax[0].legend(fontsize=8)
fig.suptitle('Val10 budget curve: fixed 32B protocol, one frozen tree; descriptive feasibility')
fig.savefig(ROOT/'reports/budget_curve.png',dpi=180)
fig.savefig(ROOT/'reports/budget_curve.pdf')
plt.close(fig)
# Offline GT timeline with true mapped classes and exact timestamps.
e=sorted((ROOT/'evaluations').glob('val_*/metrics.json'))[-1].parent
pv=json.loads((e/'per_video.json').read_text());by={(x['method'],x['video_id']):x for x in pv}
def score(x):return np.mean([x[k] for k in ['macro_f1_4','edit','F1@25','F1@50']])
vids=sorted(v['video_id'] for v in manifest('val')[0]['videos'])
deltas={v:score(by['tree75',v])-score(by['uniform_common1fps',v]) for v in vids}
case=[max(vids,key=lambda v:deltas[v]),min(vids,key=lambda v:deltas[v])]
if case[0]==case[1]:case=[vids[0],vids[-1]]
gt={}
for x in csv.DictReader(open('@@CATAFRAME_ANNOTATIONS@@')):
 vid=int(x['video_id'])
 if vid in case:gt.setdefault(vid,[]).append((int(x['start_frame'])/25,(int(x['end_frame'])+1)/25,MAP.get(int(x['phase_id']),0)))
colors=['#dddddd','#4e79a7','#f28e2b','#59a14f','#e15759']
fig,axes=plt.subplots(2,1,figsize=(14,6),layout='constrained')
for ax,vid in zip(axes,case):
 methods=['uniform_common1fps','uniform75','uniform_pair75','tree75','tree50']
 for y,method in enumerate(methods[::-1]):
  q=next((ROOT/'results').glob(f'{method}__val__vid{vid}/attempt_*/prediction.json'));p=json.loads(q.read_text());dur=p['sampling']['duration_sec']
  for s in p['segments']:
   # Parsed predictions already carry rel4 IDs; never apply original GT mapping twice.
   ax.broken_barh([(s['start_sec'],s['end_sec']-s['start_sec'])],(y-.28,.56),facecolors=colors[int(s['phase_id'])],edgecolors='white')
  for t in p['sampling']['frame_timestamps_sec']:ax.plot([t,t],[y-.38,y-.30],color='black',linewidth=.45)
 for start,end,c in gt[vid]:ax.broken_barh([(start,end-start)],(4.72,.56),facecolors=colors[c],edgecolors='white')
 ax.set_yticks(range(6),['tree50','tree75','Uniform pair75','Uniform75','Full Uniform','GT mapped'])
 ax.set_xlim(0,dur);ax.set_ylim(-.5,5.5);ax.set_title(f'vid{vid}: tree75 paired Primary delta {deltas[vid]*100:+.2f} pp');ax.grid(axis='x',alpha=.15);ax.set_xlabel('True time (seconds); ticks are selected frames')
fig.suptitle('Best and worst val10 pair-tree cases; GT shown only for offline audit')
fig.savefig(ROOT/'reports/timelines.png',dpi=170)
fig.savefig(ROOT/'reports/timelines.pdf')
plt.close(fig)
(ROOT/'reports/CASE_IDS.json').write_text(json.dumps(dict(best=case[0],worst=case[1],tree75_paired_deltas=deltas),indent=2)+'\n')
print('plots written',case)
