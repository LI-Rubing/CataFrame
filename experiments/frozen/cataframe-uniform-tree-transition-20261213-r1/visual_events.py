import json,pathlib
from PIL import Image,ImageDraw
R=pathlib.Path(__file__).resolve().parent;pool=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212/exported_1fps_jpegs');cases=[]
for fp in sorted((R/'trees').glob('transition_both__*.json')):
 z=json.loads(fp.read_text());vid=int(fp.stem.split('vid')[-1]);ee=z['transition_events']
 if ee:
  for e in ee[:2]:cases.append((vid,e))
im=Image.new('RGB',(6*256,len(cases)*220),'white');d=ImageDraw.Draw(im)
for j,(vid,e) in enumerate(cases):
 y=j*220;t=e['pool_position'];d.text((3,y+2),f"vid{vid} t={e['time_sec']:.1f} score={e['score']:.3f} (proposed event; not a phase label)",fill='black')
 for c,o in enumerate([-3,-2,-1,0,1,2]):im.paste(Image.open(pool/f'vid_{vid}'/f'{t+o:04d}.jpg').convert('RGB').resize((256,192)),(c*256,y+22))
im.save(R/'reports/proposed_event_windows.jpg',quality=92)
