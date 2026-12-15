"""Offline visual controls; no labels are fed to selection."""
import sys,pathlib,json
import numpy as np,cv2
from PIL import Image,ImageDraw
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R));from common import atomic_json
pool=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212/exported_1fps_jpegs');rows=[]
for fp in (R/'trees').glob('transition_both__*.json'):
 vid=int(fp.stem.split('vid')[-1]);z=json.loads(fp.read_text());sig=np.asarray(z['raw_signal']);shift=np.asarray(z['translation_gain']);images=[];sharp=[];white=[]
 for t in range(len(sig)):
  a=cv2.imread(str(pool/f'vid_{vid}'/f'{t:04d}.jpg'));g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);sharp.append(cv2.Laplacian(g,cv2.CV_64F).var());white.append(float((g>245).mean()))
 sharp=np.asarray(sharp);white=np.asarray(white);meta=json.loads((pathlib.Path(f'@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache/val_vid_{vid}')/'meta.json').read_text());ts=np.asarray(meta['frame_indices'])/meta['native_fps']
 for t in range(3,len(sig)-3):
  rows.append(dict(video_id=vid,pos=t,time_sec=float(ts[t]),persistent=float(sig[t]),translation_gain=float(shift[t]),white_change=float(abs(white[t]-np.median(white[t-3:t]))),white_fraction=float(white[t]),blur_ratio=float(sharp[t]/max(np.median(np.r_[sharp[t-3:t],sharp[t+1:t+4]]),1e-9)),sharpness=float(sharp[t])))
def take(key,count,reverse=True,cond=lambda r:True):
 out=[]
 for r in sorted([r for r in rows if cond(r)],key=lambda r:r[key],reverse=reverse):
  if any(r['video_id']==a['video_id'] and abs(r['pos']-a['pos'])<12 for a in out):continue
  out.append(r)
  if len(out)==count:break
 return out
cases=[]
for cat,rs in [('Persistent local candidate',take('persistent',3,cond=lambda r:r['translation_gain']<.02)),('Reflection / lighting candidate',take('white_change',2,cond=lambda r:r['persistent']<.005)),('Transient blur candidate',take('blur_ratio',2,False,lambda r:r['persistent']<.005)),('Coherent displacement candidate',take('translation_gain',2))]:
 for r in rs:cases.append(dict(category=cat,**r))
W=6*256;H=len(cases)*230;im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
for j,r in enumerate(cases):
 y=j*230;d.text((5,y+3),f"{r['category']} | vid{r['video_id']} t={r['time_sec']:.1f}s | persistent={r['persistent']:.4f} shift={r['translation_gain']:.3f} blur_ratio={r['blur_ratio']:.2f}",fill='black')
 for col,offset in enumerate([-3,-2,-1,0,1,2]):
  a=Image.open(pool/f"vid_{r['video_id']}"/f"{r['pos']+offset:04d}.jpg").convert('RGB').resize((256,192));im.paste(a,(col*256,y+25));d.text((col*256+3,y+216),f"pool {r['pos']+offset} {'before' if offset<0 else 'after'}",fill='black')
im.save(R/'reports/visual_nuisance_controls.jpg',quality=92);atomic_json(R/'audit/VISUAL_CONTROL_CASES.json',dict(selection='Ranked visual proxies only; provisional categories, no semantic ground truth',cases=cases),exclusive=False);print('VISUAL_CONTROLS_DONE')
