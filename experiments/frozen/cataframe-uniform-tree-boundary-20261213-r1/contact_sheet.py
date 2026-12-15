#!/usr/bin/env python3
"""Selection-only fixed-case visualization; no GT or predictions read."""
import pathlib,sys,json,argparse
import numpy as np
from PIL import Image,ImageDraw
import cv2
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,load_functions
from tree_selector import pool_patch
ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['val','test'],required=True);args=ap.parse_args();split=args.split
_,vs=manifest(split);vids=[921,288] if split=='val' else [270,796]
dec=load_functions(ROOT/'vendor/decode_source.py');dec['cv2']=cv2;cv2.setNumThreads(2)
canvas=Image.new('RGB',(850,90+len(vids)*3*225),'white');draw=ImageDraw.Draw(canvas)
draw.text((10,8),f'{split}: fixed-case selection-only audit (NO GT / medical labels)',fill='black')
draw.text((10,25),'Boundary arm: numerically strongest selected visual-change pair.',fill='black')
draw.text((10,42),'Other arms: nearest selected pair in true time; not a controlled visual comparison.',fill='black')
draw.text((10,59),'Heatmap: corresponding 4x4 DINO regional (1-cos)/2, fixed scale [0,1].',fill='black')
y=90
for vid in vids:
 t=json.loads((ROOT/'trees'/f'boundary_tree__{split}__vid{vid}.json').read_text());b=t['boundary_normalized'];j=max(t['selected_leafs'],key=lambda i:b[i]);bp=t['dense_source_pairs'][j];center=sum(bp)/2
 arms=[('boundary_tree',bp)]
 for method in ['coverage_tree','uniform_common1fps']:
  if method=='coverage_tree':
   s=json.loads((ROOT/'selections'/f'{method}__{split}__vid{vid}.json').read_text());idx=s['frame_indices']
  else:
   p=next((ROOT/'results').glob(f'{method}__{split}__vid{vid}/attempt_*/prediction.json'));idx=json.loads(p.read_text())['sampling']['frame_indices']
  pairs=[idx[i:i+2] for i in range(0,len(idx),2)];pair=min(pairs,key=lambda p:abs(sum(p)/2-center));arms.append((method,pair))
 indices=sorted({i for _,pair in arms for i in pair});frames,info=dec['decode_specific_frames'](vs[vid]['video_path'],indices,max_pixels=50176);frames=dict(zip(info['frame_indices'],frames))
 fd=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')/f'{split}_vid_{vid}';meta=json.loads((fd/'meta.json').read_text());lookup={f:i for i,f in enumerate(meta['frame_indices'])};p=pool_patch(np.load(fd/'dino_patch.npy',mmap_mode='r'))
 for method,pair in arms:
  draw.text((10,y),f'vid{vid} {method}: true times {pair[0]/vs[vid]["fps"]:.2f}s / {pair[1]/vs[vid]["fps"]:.2f}s',fill='black')
  for col,idx in enumerate(pair):canvas.paste(Image.fromarray(frames[idx]).resize((256,192)),(10+col*270,y+20))
  heat=np.clip((1-np.sum(p[lookup[pair[0]]]*p[lookup[pair[1]]],axis=-1))/2,0,1);rgb=np.stack([255*heat,255*(1-heat),np.zeros_like(heat)],axis=-1).astype('uint8');canvas.paste(Image.fromarray(rgb).resize((160,160),Image.Resampling.NEAREST),(570,y+30));draw.text((740,y+35),f'mean\n{heat.mean():.3f}',fill='black');y+=225
out=ROOT/'reports'/split;out.mkdir(exist_ok=True,parents=True);canvas.save(out/'selection_contact.jpg',quality=93);print(out/'selection_contact.jpg')
