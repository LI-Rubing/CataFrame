#!/usr/bin/env python3
import csv,json,pathlib,random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image,ImageDraw,ImageFont
HERE=pathlib.Path(__file__).resolve().parent;REPO=HERE.parent;OUT=HERE/'reports/alignments';OUT.mkdir(parents=True,exist_ok=True)
videos={v['video_id']:v for v in json.loads((HERE/'manifests/val10_manifest.json').read_text())['videos']};gtall=json.loads((HERE/'audit/gt_all_annotated_intervals.json').read_text());build=json.loads((HERE/'audit/E45_BUILD_RECORD.json').read_text())
base={}
for p in (HERE/'baseline_reused').glob('vid_*/prediction.json'):
 r=json.loads(p.read_text());base[r['video_id']]=r
res={}
for p in (HERE/'results').glob('*/attempt_*/prediction.json'):
 r=json.loads(p.read_text());res[r['job_id']]=r
colors=['#eeeeee','#d95f5f','#4c78a8','#59a14f','#b07aa1'];cmap=ListedColormap(colors)
def raster(segs,n,fps):
 a=np.zeros(n,dtype=int)
 for s in segs:a[max(0,int(round(s['start_sec']*fps))):min(n,int(round(s['end_sec']*fps)))]=int(s['phase_id'])
 return a
def plot_case(vid,title,recs,path,focus=None):
 v=videos[vid];n=v['n_frames'];fps=v['fps'];gt=np.zeros(n,dtype=int)
 for s in gtall[str(vid)]:gt[s['start_frame']:s['end_frame']]=s['class_id']
 rows=[('GT',gt)]+[(label,raster(r['segments'],n,fps)) for label,r in recs]
 fig,ax=plt.subplots(figsize=(14,3.1))
 for y,(lab,arr) in enumerate(rows):ax.imshow(arr[None,:],aspect='auto',interpolation='nearest',extent=[0,v['duration_sec'],y-.4,y+.4],cmap=cmap,vmin=0,vmax=4)
 if focus:
  for yy in (0,len(rows)-1):ax.axvspan(focus[0],focus[1],color='#f2a900',alpha=0.10)
 ax.set_yticks(range(len(rows)));ax.set_yticklabels([x[0] for x in rows]);ax.set_xlim(0,v['duration_sec']);ax.set_xlabel('seconds');ax.set_title(title,loc='left');fig.tight_layout();fig.savefig(path,dpi=180);fig.savefig(path.with_suffix('.pdf'));plt.close(fig)
# E4 four cases, no combining the two 856 instances.
e4figs=[]
for i,r in enumerate(build['e4']):
 tag=f'case{i+1:02d}';vid=r['video_id'];k=len(json.loads((HERE/f'manifests/E2__nested_uniform_0p0625fps__vid{vid}.json').read_text())['pool_positions']);same=res[f'E45__e4_same_instance_recovery__k{k}__vid{vid}__{tag}'];cross=res[f'E45__e4_cross_instance_recovery__k{k}__vid{vid}__{tag}'];path=OUT/f'E4_{r["case_id"]}.png';plot_case(vid,f'E4 {r["case_id"]} | audit-only GT class {r["class_id"]}',[('base',base[vid]),('same instance',same),('cross instance',cross)],path,(next(g['start_sec'] for g in json.load(open(HERE/'audit/gt_target_instances.json'))[str(vid)] if g['target_instance']==r['target_instance']),next(g['end_sec'] for g in json.load(open(HERE/'audit/gt_target_instances.json'))[str(vid)] if g['target_instance']==r['target_instance'])));e4figs.append(path)
# E5 10 videos: base, boundary proxy, interior proxy.
e5figs=[]
for vid in sorted(videos):
 k=len(base[vid]['sampling']['frame_indices']);b=res[f'E45__e5_boundary_proxy__k{k}__vid{vid}__e5'];inn=res[f'E45__e5_interior_proxy__k{k}__vid{vid}__e5'];path=OUT/f'E5_video_{vid}.png';plot_case(vid,f'E5 video {vid} | GT time-position proxy',[('base',base[vid]),('boundary proxy',b),('interior proxy',inn)],path);e5figs.append(path)
# Compact contact sheets of per-case figures.
def aggregate(paths,dest,title):
 ims=[Image.open(p).convert('RGB') for p in paths];w=max(im.width for im in ims);h=max(im.height for im in ims);sheet=Image.new('RGB',(w,h*len(ims)),'white');d=ImageDraw.Draw(sheet)
 for i,im in enumerate(ims):sheet.paste(im,(0,i*h))
 sheet.save(dest)
aggregate(e4figs,OUT/'E4_all_cases.png','E4');aggregate(e5figs,OUT/'E5_all_videos.png','E5')
# Small blinded sample set: alternate arm by video, never selected by model outcome.
rows=[]
jpgs={v:REPO/f'cataframe-whole-video-val10-20261212/exported_1fps_jpegs/vid_{v}' for v in videos}
review=[];mapping=[]
for i,r in enumerate(build['e5']):
 arm='boundary' if i%2==0 else 'interior';cand=r[arm];sid=f'S{i+1:02d}';fp1=jpgs[r['video_id']]/f"{cand['positions'][0]:04d}.jpg";fp2=jpgs[r['video_id']]/f"{cand['positions'][1]:04d}.jpg"
 review.append({'sample_id':sid,'frame_1':str(fp1),'frame_2':str(fp2),'timestamp_1_sec':cand['times_sec'][0],'timestamp_2_sec':cand['times_sec'][1],'same_operation_yes_no_uncertain':'','change_source_operation_camera_blur_lighting_other_uncertain':'','confidence_1_to_5':'','notes':''})
 mapping.append({'sample_id':sid,'video_id':r['video_id'],'arm':arm,'target_instance':r['target_instance'],'class_id':r['class_id'],'pool_positions':cand['positions']})
# Render opaque blind sheet.
try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',15)
except Exception:font=ImageFont.load_default()
thumb=(260,195);margin=20;rowh=260;sheet=Image.new('RGB',(thumb[0]*2+margin*3,rowh*len(review)+margin),'white');dr=ImageDraw.Draw(sheet)
for i,x in enumerate(review):
 y=i*rowh+margin;dr.text((margin,y),x['sample_id'],fill='black',font=font)
 for j in range(2):
  p=jpgs[mapping[i]['video_id']]/f'{mapping[i]["pool_positions"][j]:04d}.jpg';im=Image.open(p).convert('RGB').resize(thumb);xx=margin+j*(thumb[0]+margin);sheet.paste(im,(xx,y+24));dr.text((xx,y+24+thumb[1]+4),f'{x["timestamp_1_sec"] if j==0 else x["timestamp_2_sec"]:.2f}s',font=font,fill='black')
sheet.save(HERE/'reports/E5_blind_review_contact_sheet.png')
with (HERE/'reports/E5_blind_review_form.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
(HERE/'audit/BLIND_REVIEW_KEY.json').write_text(json.dumps(mapping,indent=2)+'\n')
print('ALIGNMENTS',OUT);print('BLIND',HERE/'reports/E5_blind_review_contact_sheet.png')
