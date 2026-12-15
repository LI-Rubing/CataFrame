#!/usr/bin/env python3
"""CPU visualization of frozen tree nodes, selected without outputs or GT."""
import pathlib,sys,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import cv2
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from common import ROOT,manifest,load_functions
vm=manifest('test')[1];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',18)
decode=load_functions(ROOT/'vendor/decode_source.py');decode['cv2']=cv2
vids=[269,270];cases=[]
for vid in vids:
 tree=json.loads((ROOT/'trees'/f'vid{vid}.json').read_text());nodes=[x for x in tree['cut'] if x['end']-x['start']>1]
 node=max(nodes,key=lambda x:x['end']-x['start']);leaves=list(range(node['start'],node['end']))
 if len(leaves)>4:
  leaves=sorted(set([leaves[0],leaves[len(leaves)//2],node['rep'],leaves[-1]]))
 cases.append((vid,tree,node,leaves))
w=1210;h=90+len(cases)*335;canvas=Image.new('RGB',(w,h),'white');draw=ImageDraw.Draw(canvas)
draw.text((12,10),'Frozen Uniform -> adjacent pair-tree compression',font=bold,fill='black')
draw.text((12,38),'Examples chosen by node size only. Green = retained real pair; gray = omitted original Uniform pair.',font=font,fill='#444444')
for row,(vid,tree,node,leaves) in enumerate(cases):
 y=75+row*335;draw.text((12,y),f"vid{vid}: node leaves [{node['start']}, {node['end']}); retained medoid leaf {node['rep']}",font=bold,fill='black')
 indices=[i for leaf in leaves for i in tree['source_frame_indices'][2*leaf:2*leaf+2]]
 frames,info=decode['decode_specific_frames'](vm[vid]['video_path'],indices,max_pixels=50176)
 bank={i:Image.fromarray(frame).convert('RGB') for i,frame in zip(indices,frames)}
 for col,leaf in enumerate(leaves):
  x=12+col*300;idx=tree['source_frame_indices'][2*leaf:2*leaf+2];kept=leaf==node['rep'];color='#1a9850' if kept else '#aaaaaa'
  draw.rectangle((x-2,y+30,x+286,y+316),outline=color,width=4)
  draw.text((x+5,y+35),f"leaf {leaf}: {'KEEP' if kept else 'OMIT'}",font=bold,fill=color)
  for j,i in enumerate(idx):
   pic=bank[i];pic.thumbnail((276,105));canvas.paste(pic,(x+5,y+65+j*123))
   draw.text((x+5,y+171+j*123),f'source={i}, time={i/vm[vid]["fps"]:.2f}s',font=font,fill='black')
out=ROOT/'reports/tree_nodes_contact.jpg';canvas.save(out,quality=94);print(out)
