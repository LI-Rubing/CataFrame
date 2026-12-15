#!/usr/bin/env python3
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,json,hashlib,math
from pathlib import Path
import av,cv2,numpy as np
from PIL import Image,ImageDraw

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--root',required=True,type=Path)
 ap.add_argument('--key',required=True,type=Path)
 ap.add_argument('--manifest',required=True,type=Path)
 ap.add_argument('--pool',required=True,type=Path)
 a=ap.parse_args()
 key=json.loads(a.key.read_text())
 vs={v['video_id']:v for v in json.loads(a.manifest.read_text())['videos']}
 out=a.root/'review_blind'; clips=out/'clips'; clips.mkdir(parents=True,exist_ok=True)
 cv2.setNumThreads(2)
 records=[]
 for x in key:
  bid=x['blind_id']; vid=x['video_id']; p=x['position']; v=vs[vid]
  # 3-frame contact image from cached 1fps JPEG pool.
  positions=[p-2,p,p+2]
  paths=[a.pool/f'vid_{vid}'/f'{q:04d}.jpg' for q in positions]
  ims=[Image.open(p).convert('RGB') for p in paths]
  W=sum(i.width for i in ims); H=max(i.height for i in ims)+24
  canvas=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(canvas); d.text((8,2),bid,fill='black')
  xx=0
  for im in ims:
   canvas.paste(im,(xx,24)); xx+=im.width
  jpg=out/f'{bid}.jpg'; canvas.save(jpg,quality=95)
  # Native ±2 s clip, output timeline starts at zero.
  center=round(x['time_sec']*v['fps']); start=max(0,center-50); end=min(v['n_frames'],center+51); dest=clips/f'{bid}.mp4'
  cap=cv2.VideoCapture(v['video_path']); assert cap.isOpened(); cap.set(cv2.CAP_PROP_POS_FRAMES,start); assert round(cap.get(cv2.CAP_PROP_POS_FRAMES))==start
  cont=av.open(str(dest),'w'); cont.metadata.clear(); stream=cont.add_stream('libx264',rate=25); stream.width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); stream.height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); stream.pix_fmt='yuv420p'; stream.options={'crf':'18','preset':'fast','threads':'2'}; count=0
  for i in range(start,end):
   ok,frame=cap.read(); assert ok,(bid,i)
   vf=av.VideoFrame.from_ndarray(frame,format='bgr24')
   for packet in stream.encode(vf): cont.mux(packet)
   count+=1
  for packet in stream.encode(): cont.mux(packet)
  cont.close(); cap.release()
  with av.open(str(dest)) as check:
   decoded=list(check.decode(video=0)); assert len(decoded)==count; assert decoded[0].pts==0
  records.append(dict(blind_id=bid,video_id=vid,source_frame_positions=positions,center_source_frame=center,clip_start_source_frame=start,clip_end_source_frame_exclusive=end,fps=v['fps'],native_resolution=[stream.width,stream.height],frames=count,duration_sec=count/v['fps'],jpg_sha256=sha(jpg),mp4_sha256=sha(dest),audio=False,output_timeline_starts_at_zero=True))
  print('MEDIA_COMPLETE',bid,count,flush=True)
 (a.root/'private/C100_MEDIA_SOURCE_KEY.json').write_text(json.dumps(records,indent=2))
 # Index page with 3-frame image and native clip.
 html='<meta charset="utf-8"><h1>Chapter 4.3 Top10/rest90 blind review — unreviewed</h1><p>100 windows, 10 videos, 5 Top10 + 5 rest90 per video. IDs are randomized; arm, score, GT, time, and predictions are hidden. Each row shows before / center / after and a native ±2 s clip.</p>'
 for x in key:
  bid=x['blind_id'];html+=f'<p>{bid}</p><img src="{bid}.jpg"><br><video controls preload="none" width="720" src="clips/{bid}.mp4"></video><hr>'
 (out/'index.html').write_text(html)
 # 10x10 contact atlas.
 thumb_w,thumb_h=256,216; cols,rows=10,10
 atlas=Image.new('RGB',(cols*thumb_w,rows*thumb_h),'white')
 for i,x in enumerate(key):
  bid=x['blind_id'];im=Image.open(out/f'{bid}.jpg').convert('RGB').resize((thumb_w,thumb_h));atlas.paste(im,((i%cols)*thumb_w,(i//cols)*thumb_h))
 atlas.save(out/'atlas.jpg',quality=92)
 print('MEDIA_ALL_COMPLETE',len(records),flush=True)

if __name__=='__main__':main()
