import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import pathlib,json,hashlib,collections
import av,cv2,numpy as np
R=pathlib.Path(__file__).resolve().parent
cv2.setNumThreads(2)
keys=json.loads((R/'private/review_sampling_key.json').read_text());vs={v['video_id']:v for v in json.loads((R/'provenance/val10_manifest.json').read_text())['videos']};out=R/'review_blind/clips';out.mkdir(exist_ok=True)
records=[]
for x in keys:
 v=vs[x['video_id']];center=round(x['time_sec']*v['fps']);start=max(0,center-50);end=min(v['n_frames'],center+51);dest=out/f'{x["blind_id"]}.mp4'
 cap=cv2.VideoCapture(v['video_path']);assert cap.isOpened();cap.set(cv2.CAP_PROP_POS_FRAMES,start);assert round(cap.get(cv2.CAP_PROP_POS_FRAMES))==start
 cont=av.open(str(dest),'w');cont.metadata.clear();stream=cont.add_stream('libx264',rate=25);stream.width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));stream.height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));stream.pix_fmt='yuv420p';stream.options={'crf':'18','preset':'fast','threads':'2'};count=0
 for i in range(start,end):
  ok,frame=cap.read();assert ok,(x['blind_id'],i)
  vf=av.VideoFrame.from_ndarray(frame,format='bgr24')
  for packet in stream.encode(vf):cont.mux(packet)
  count+=1
 for packet in stream.encode():cont.mux(packet)
 cont.close();cap.release()
 with av.open(str(dest)) as check:
  decoded=list(check.decode(video=0));assert len(decoded)==count
  assert decoded[0].pts==0
 records.append(dict(blind_id=x['blind_id'],video_id=x['video_id'],start_source_frame=start,end_source_frame_exclusive=end,center_source_frame=center,fps=v['fps'],native_resolution=[stream.width,stream.height],frames=count,duration_sec=count/v['fps'],file_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),audio=False,output_timeline_starts_at_zero=True))
 print('BLIND_CLIP_COMPLETE',x['blind_id'],count,flush=True)
(R/'private/blind_clip_source_key.json').write_text(json.dumps(records,indent=2))
p=R/'review_blind/index.html';html=p.read_text()
for x in keys:
 bid=x['blind_id'];html=html.replace(f'<img src="{bid}.jpg">',f'<img src="{bid}.jpg"><br><video controls preload="none" width="720" src="clips/{bid}.mp4"></video>')
p.write_text(html)
print('BLIND_CLIPS_COMPLETE',len(records),flush=True)
