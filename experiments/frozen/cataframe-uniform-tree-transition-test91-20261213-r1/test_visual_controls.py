"""Post-freeze source-pixel diagnostics; no GT or model outputs read."""
import sys,pathlib,json,collections,bisect
import numpy as np,cv2
from PIL import Image,ImageDraw
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from common import manifest,load_functions,atomic_json
cv2.setNumThreads(2);vm={k:v for k,v in manifest('test')[1].items() if v.get('split')=='test'};candidates=collections.defaultdict(list)
OLD=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-uniform-tree-boundary-20261213-r1')
for p in (R/'trees').glob('transition_both__test__vid*.json'):
 vid=int(p.stem.split('vid')[-1]);z=json.loads(p.read_text());meta=json.loads((pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')/f'test_vid_{vid}'/'meta.json').read_text());src=meta['frame_indices'];raw=np.asarray(z['raw_signal']);gain=np.asarray(z['translation_gain']);n=len(src)
 for typ,arr in [('persistent',raw),('translation',gain)]:
  for t in np.argsort(arr)[-5:]:
   t=int(t)
   if 3<=t<n-3:candidates[typ].append(dict(video_id=vid,pos=t,source=src,time_sec=src[t]/vm[vid]['fps'],persistent=float(raw[t]),translation_gain=float(gain[t]),rank_value=float(arr[t])))
 for e in z['transition_events']:
  t=e['pool_position']
  if 3<=t<n-3:candidates['clear_event'].append(dict(video_id=vid,pos=t,source=src,time_sec=src[t]/vm[vid]['fps'],persistent=float(raw[t]),translation_gain=float(gain[t]),rank_value=min(e['before_clarity'],e['after_clarity'])))
 old=json.loads((OLD/'trees'/f'boundary_tree__test__vid{vid}.json').read_text());b=np.asarray(old['boundary_raw'])
 for i in np.argsort(b)[-5:]:
  pair=old['dense_source_pairs'][int(i)];t=bisect.bisect_left(src,pair[1]);
  if 3<=t<n-3 and raw[t]<.001:candidates['spike_suppressed'].append(dict(video_id=vid,pos=t,source=src,time_sec=src[t]/vm[vid]['fps'],persistent=float(raw[t]),translation_gain=float(gain[t]),rank_value=float(b[i])))
cases=[]
for typ in ['clear_event','persistent','spike_suppressed','translation']:
 own=[]
 for x in sorted(candidates[typ],key=lambda x:(-x['rank_value'],x['video_id'],x['pos'])):
  if any(x['video_id']==r['video_id'] for r in own):continue
  if any(x['video_id']==r['video_id'] and abs(x['pos']-r['pos'])<10 for r in cases):continue
  own.append(dict(category=typ,**x))
  if len(own)==2:break
 cases.extend(own)
byvid=collections.defaultdict(set)
for c in cases:
 for offset in [-3,-2,-1,0,1,2]:byvid[c['video_id']].add(c['source'][c['pos']+offset])
dec=load_functions(R/'vendor/decode_source.py');dec['cv2']=cv2;bank={}
for vid,ss in byvid.items():
 wanted=sorted(ss)
 if len(wanted)%2:wanted=sorted(wanted+[next(i for i in range(vm[vid]['n_frames']) if i not in ss)])
 frames,meta=dec['decode_specific_frames'](vm[vid]['video_path'],wanted,max_pixels=50176)
 for i,a in zip(meta['frame_indices'],frames):bank[vid,i]=a
im=Image.new('RGB',(1536,len(cases)*235),'white');draw=ImageDraw.Draw(im);summary=[]
for row,c in enumerate(cases):
 y=row*235;draw.text((3,y+2),f"{c['category']} | vid{c['video_id']} t={c['time_sec']:.1f}s | persistent={c['persistent']:.4f} translation_gain={c['translation_gain']:.3f} | proxy category only",fill='black');stats=[]
 for col,offset in enumerate([-3,-2,-1,0,1,2]):
  i=c['source'][c['pos']+offset];a=bank[c['video_id'],i];gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);stats.append(dict(source_frame=i,time_sec=i/vm[c['video_id']]['fps'],sharpness=float(cv2.Laplacian(gray,cv2.CV_64F).var()),bright_fraction=float((gray>245).mean())));im.paste(Image.fromarray(a).resize((256,192)),(col*256,y+25));draw.text((col*256+3,y+218),f"{i/vm[c['video_id']]['fps']:.2f}s",fill='black')
 summary.append({k:v for k,v in c.items() if k!='source'}|dict(frames=stats))
im.save(R/'reports/test91_visual_signal_controls.jpg',quality=92);atomic_json(R/'reports/TEST_VISUAL_CONTROL_PROVENANCE.json',dict(selection='Feature-only fixed ranking after selection freeze; no GT/predictions and no selector changes',cases=summary),exclusive=False);print('TEST_VISUAL_CONTROLS_COMPLETE',flush=True)
