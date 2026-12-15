#!/usr/bin/env python3
"""CPU-only E3 contrast report and audit-side contact sheet."""
from __future__ import annotations
import csv,json,pathlib,statistics
from PIL import Image,ImageDraw,ImageFont
HERE=pathlib.Path(__file__).resolve().parent
REPO=HERE.parent
record=json.loads((HERE/'audit/BASE_BUILD_RECORD.json').read_text())
rows=[]
for v in record['records']:
    for r in v['replacements']:
        a,b=r['visual_replacement'],r['random_replacement']
        rows.append({
            'video_id':v['video_id'],'k':v['k'],'target_instance':r['target_instance'],'class_id':r['class_id'],'pair_rank':r['pair_rank'],
            'source_pool_positions':r['source_pair'],'source_timestamps_sec':r['source_times_sec'],
            'visual_pool_positions':a['positions'],'visual_timestamps_sec':a['times_sec'],
            'random_pool_positions':b['positions'],'random_timestamps_sec':b['times_sec'],
            'visual_similarity':a['visual_similarity'],'random_similarity':b['visual_similarity'],
            'similarity_contrast':a['visual_similarity']-b['visual_similarity'],
            'visual_quality':a['quality'],'random_quality':b['quality'],'quality_abs_diff':abs(a['quality']-b['quality']),
            'visual_mean_abs_time_offset_sec':a['mean_abs_time_offset_sec'],'random_mean_abs_time_offset_sec':b['mean_abs_time_offset_sec'],
            'time_offset_abs_diff_sec':abs(a['mean_abs_time_offset_sec']-b['mean_abs_time_offset_sec']),
            'visual_pair_span_error_sec':a['pair_span_error_sec'],'random_pair_span_error_sec':b['pair_span_error_sec'],
            'pair_span_error_abs_diff_sec':abs(a['pair_span_error_sec']-b['pair_span_error_sec']),
            'visual_semantic_validity':'unverified','random_semantic_validity':'unverified',
        })
out=HERE/'reports';out.mkdir(exist_ok=True)
with (out/'E3_pair_contrast.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
    for row in rows:w.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})
metrics={}
for key in ['visual_similarity','random_similarity','similarity_contrast','quality_abs_diff','time_offset_abs_diff_sec','pair_span_error_abs_diff_sec']:
    vals=[r[key] for r in rows]
    metrics[key]={'mean':statistics.mean(vals),'median':statistics.median(vals),'min':min(vals),'max':max(vals)}
metrics.update({
    'n_pairs':len(rows),'n_videos':len({r['video_id'] for r in rows}),
    'contrast_ge_0_02':sum(r['similarity_contrast']>=.02 for r in rows),
    'contrast_ge_0_05':sum(r['similarity_contrast']>=.05 for r in rows),
    'both_visual_similarity_ge_0_95':sum(r['visual_similarity']>=.95 and r['random_similarity']>=.95 for r in rows),
    'interpretation':'insufficient_for_substitution_claim' if sum(r['similarity_contrast']>=.05 for r in rows)<len(rows)/2 else 'candidate_for_substitution_pilot',
    'claim_boundary':'Only local one-second temporal perturbation robustness if contrast is low; never semantic substitutability.',
})
(out/'E3_contrast_summary.json').write_text(json.dumps(metrics,indent=2)+'\n')

# Audit-side visualization: one minimum, median, and maximum contrast pair.
ordered=sorted(rows,key=lambda r:r['similarity_contrast'])
idx=sorted({0,len(ordered)//2,len(ordered)-1})
cases=[ordered[i] for i in idx]
jpgs={}
for v in record['records']:
    vv=v['video_id']; jpgs[vv]=REPO/f'cataframe-whole-video-val10-20261212/exported_1fps_jpegs/vid_{vv}'
thumb=(240,180); cellw=280; cellh=250; labelh=95; margin=20
canvas=Image.new('RGB',(cellw*6+margin*2, len(cases)*(cellh+labelh)+margin*2),'white')
d=ImageDraw.Draw(canvas)
try: font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',15); small=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',13)
except Exception: font=ImageFont.load_default(); small=font
for ri,row in enumerate(cases):
    y=margin+ri*(cellh+labelh)
    title=(f"vid {row['video_id']} pair {row['pair_rank']} | audit-only GT class {row['class_id']} inst {row['target_instance']} | "
           f"sim {row['visual_similarity']:.4f}/{row['random_similarity']:.4f}, Δ={row['similarity_contrast']:.4f} | "
           f"quality Δ={row['quality_abs_diff']:.3f}, time Δ={row['time_offset_abs_diff_sec']:.2f}s, span Δ={row['pair_span_error_abs_diff_sec']:.2f}s")
    d.text((margin,y),title,fill='black',font=font)
    groups=[('SOURCE',row['source_pool_positions'],row['source_timestamps_sec']),('VISUAL +1s NEIGHBOR (unverified)',row['visual_pool_positions'],row['visual_timestamps_sec']),('MATCHED CONTROL (unverified)',row['random_pool_positions'],row['random_timestamps_sec'])]
    for gi,(name,pos,ts) in enumerate(groups):
        for j,p in enumerate(pos):
            x=margin+(gi*2+j)*cellw
            yy=y+25
            path=jpgs[row['video_id']]/f'{int(p):04d}.jpg'
            im=Image.open(path).convert('RGB').resize(thumb)
            canvas.paste(im,(x,yy))
            d.rectangle((x,yy,x+thumb[0],yy+thumb[1]),outline='#888')
            d.text((x,yy+thumb[1]+4),f"{name}\nframe {p} | {ts[j]:.2f}s",fill='black',font=small)
    d.text((margin,y+cellh+25),'GT labels are audit-only. Visual similarity and same GT stage do not establish same or different surgical operation.',fill='#7a1f1f',font=small)
canvas.save(out/'E3_contact_sheet.png')
print(json.dumps(metrics,indent=2))
