import json,csv
from pathlib import Path
from collections import Counter
R=Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-chapter4-evidence-20261213-r1')
F=json.loads(Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-ch4-43-lowchange-20261213-r1/private/TOP10_REST90_FREEZE.json').read_text())
old=json.loads((R/'private/review_sampling_key.json').read_text())
pos_group={}
for vid,v in F['videos'].items():
    for p in v['top_positions']: pos_group[(int(vid),p)]='top10'
    for p in v['rest_positions']: pos_group[(int(vid),p)]='rest90'
rows=[]
for x in old:
    key=(x['video_id'],x['position'])
    g=pos_group.get(key,'unknown')
    rows.append(dict(blind_id=x['blind_id'],video_id=x['video_id'],old_stratum=x['stratum'],old_inclusion_probability=x['inclusion_probability'],new_group=g))
print('counts_by_old_stratum',Counter((r['old_stratum'],r['new_group']) for r in rows))
print('rest90_total',sum(r['new_group']=='rest90' for r in rows))
print('top10_total',sum(r['new_group']=='top10' for r in rows))
print('complete_probability',all(r['old_inclusion_probability']>0 for r in rows))
print('unknown', [r for r in rows if r['new_group']=='unknown'])
out=Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-ch4-43-lowchange-20261213-r1/outputs/old50_reuse_audit.csv')
with out.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('WROTE',out)
