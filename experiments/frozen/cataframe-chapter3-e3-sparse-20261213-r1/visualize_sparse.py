#!/usr/bin/env python3
import csv,json,pathlib,statistics
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
HERE=pathlib.Path(__file__).resolve().parent;REPO=HERE.parent;REP=HERE/'reports';REP.mkdir(exist_ok=True)
b=json.loads((HERE/'audit/SPARSE_BUILD_RECORD.json').read_text());rows=[]
for r in b['records']:
 a,c=r['visual_pair'],r['control_pair'];rows.append({'video_id':r['video_id'],'k':r['k'],'class_id':r['class_id'],'target_instance':r['target_instance'],'target_pair_rank':r['target_pair_rank'],'legal_window_sec':r['legal_window_sec'],'candidate_pairs':r['candidate_pairs'],'replacement_ratio':r['replacement_ratio'],'source_pool_positions':r['source_pair'],'source_timestamps_sec':r['source_times_sec'],'visual_pool_positions':a['positions'],'visual_timestamps_sec':a['times_sec'],'control_pool_positions':c['positions'],'control_timestamps_sec':c['times_sec'],'visual_similarity':a['visual_similarity'],'control_similarity':c['visual_similarity'],'similarity_contrast':a['visual_similarity']-c['visual_similarity'],'visual_quality':a['quality'],'control_quality':c['quality'],'quality_abs_diff':r['quality_match_abs'],'visual_mean_abs_time_offset_sec':a['mean_abs_time_offset_sec'],'control_mean_abs_time_offset_sec':c['mean_abs_time_offset_sec'],'time_offset_abs_diff_sec':r['time_match_abs_sec'],'visual_pair_span_error_sec':a['pair_span_error_sec'],'control_pair_span_error_sec':c['pair_span_error_sec'],'pair_span_error_abs_diff_sec':r['span_match_abs_sec'],'control_band':r['control_band'],'semantic_validity':'unverified'})
with (REP/'E3_sparse_pair_contrast.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
 for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})
metrics={}
for k in ['similarity_contrast','quality_abs_diff','time_offset_abs_diff_sec','pair_span_error_abs_diff_sec','legal_window_sec','replacement_ratio']:
 v=[float(r[k]) for r in rows];metrics[k]={'mean':statistics.mean(v),'median':statistics.median(v),'min':min(v),'max':max(v)}
metrics.update({'n_pairs':len(rows),'n_videos':len({r['video_id'] for r in rows}),'class_counts':dict(Counter(int(r['class_id']) for r in rows)),'pairs_contrast_ge_0_05':sum(float(r['similarity_contrast'])>=.05 for r in rows),'control_relaxed':sum(r['control_band']!='predeclared' for r in rows),'semantic_validity':'unverified','manipulation_check':'visual pair similarity exceeds matched-control pair similarity; this is not operation annotation'})
(REP/'E3_sparse_contrast_summary.json').write_text(json.dumps(metrics,indent=2)+'\n')
# Fixed examples: first/middle/last video id, never chosen by contrast.
cases=[rows[0],rows[len(rows)//2],rows[-1]]
jpgs={r['video_id']:REPO/f'cataframe-whole-video-val10-20261212/exported_1fps_jpegs/vid_{r["video_id"]}' for r in rows}
try:font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',15);small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',13)
except Exception:font=small=ImageFont.load_default()
thumb=(220,165);cw=250;rh=355;margin=20
cv=Image.new('RGB',(cw*6+margin*2,rh*len(cases)+margin*2),'white');d=ImageDraw.Draw(cv)
for ri,r in enumerate(cases):
 y=margin+ri*rh
 d.text((margin,y),f"vid {r['video_id']} | audit-only GT class {r['class_id']} inst {r['target_instance']} | pair {r['target_pair_rank']} | K={r['k']} | replaced 2/{r['k']} ({100*float(r['replacement_ratio']):.2f}%) | legal window {float(r['legal_window_sec']):.1f}s",font=font,fill='black')
 groups=[('SOURCE',r['source_pool_positions'],r['source_timestamps_sec']),('VISUAL',r['visual_pool_positions'],r['visual_timestamps_sec']),('MATCHED CONTROL',r['control_pool_positions'],r['control_timestamps_sec'])]
 for gi,(name,pos,ts) in enumerate(groups):
  for j,p in enumerate(pos):
   x=margin+(gi*2+j)*cw;path=jpgs[r['video_id']]/f'{int(p):04d}.jpg';im=Image.open(path).convert('RGB').resize(thumb);cv.paste(im,(x,y+26));d.rectangle((x,y+26,x+thumb[0],y+26+thumb[1]),outline='#888');d.text((x,y+195),f'{name}: {float(ts[j]):.2f}s',font=small,fill='black')
 d.text((margin,y+225),f"similarity V/C={float(r['visual_similarity']):.4f}/{float(r['control_similarity']):.4f}, Δ={float(r['similarity_contrast']):.4f}; time residual={float(r['time_offset_abs_diff_sec']):.2f}s; span residual={float(r['pair_span_error_abs_diff_sec']):.2f}s; quality residual={float(r['quality_abs_diff']):.3f}",font=small,fill='black')
 d.text((margin,y+250),'GT labels are audit-only. Visual/control similarity is a manipulation check, not a same-operation or different-operation label.',font=small,fill='#7a1f1f')
cv.save(REP/'E3_sparse_contact_sheet.png')
print(json.dumps(metrics,indent=2))
