import json
from pathlib import Path
from collections import Counter,defaultdict
R=Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-ch4-43-lowchange-20261213-r1')
key=json.loads((R/'private/C100_SAMPLING_KEY.json').read_text())
media=json.loads((R/'private/C100_MEDIA_SOURCE_KEY.json').read_text())
summary=json.loads((R/'outputs/C100_SAMPLING_SUMMARY.json').read_text())
byvid=defaultdict(list)
for x in key:byvid[x['video_id']].append(x)
issues=[]
for vid,xs in byvid.items():
 c=Counter(x['arm'] for x in xs)
 if c!=Counter({'top10':5,'rest90':5}):issues.append((vid,'counts',dict(c)))
 tops=sorted(x['position'] for x in xs if x['arm']=='top10'); rests=sorted(x['position'] for x in xs if x['arm']=='rest90')
 if any(b-a<5 for a,b in zip(tops,tops[1:])):issues.append((vid,'top_spacing',tops))
 if any(b-a<5 for a,b in zip(rests,rests[1:])):issues.append((vid,'rest_spacing',rests))
 if any(p%5 for p in rests):issues.append((vid,'rest_mod5',rests))
 if any(abs(p-q)<5 for p in tops for q in rests):issues.append((vid,'cross_overlap',tops,rests))
files={
 'jpg':len(list((R/'review_blind').glob('C*.jpg'))),
 'mp4':len(list((R/'review_blind/clips').glob('C*.mp4'))),
 'index':(R/'review_blind/index.html').exists(),
 'atlas':(R/'review_blind/atlas.jpg').exists(),
 'public_manifest':(R/'outputs/C100_PUBLIC_SAMPLE_MANIFEST.csv').exists(),
}
if files['jpg']!=100 or files['mp4']!=100:issues.append(('files',files))
if any(x['inclusion_probability']<=0 for x in key):issues.append(('inclusion_probability',))
print('n',len(key),'top',sum(x['arm']=='top10' for x in key),'rest',sum(x['arm']=='rest90' for x in key))
print('per_video', {vid:dict(Counter(x['arm'] for x in xs)) for vid,xs in sorted(byvid.items())})
print('files',files)
print('issues',issues)
print('media_records',len(media))
