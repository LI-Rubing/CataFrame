"""Compare adapter's dense scoring directly to official exported score code."""
import ast,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'deps'),str(ROOT)]
import numpy as np
from prism_selector import stage1,scores_and_selection,official_functions
source=(ROOT/'official/main_act.py').read_text()
start=source.index('    total_frames = len(frames)',source.index('# 10) Compile'))
end=source.index('    # Write JSON for all frames',start)
code='\n'.join(line[4:] if line.startswith('    ') else line for line in source[start:end].splitlines())
rng=np.random.default_rng(20261213);checks=0
for n in [16,47,108]:
 f=rng.normal(size=(n,8)).astype('float32');nums=list(range(1,n+1,2));adapt=nums[::2]
 for labels in [[],['instrument visible'],['tissue contact','tool withdrawal','glare']]:
  cos=rng.normal(size=(len(nums),len(labels))).astype('float32')
  s=dict(filtered_numbers=nums,adaptive_numbers=adapt)
  pos,d=scores_and_selection(f,s,cos,labels,min(8,n))
  clip_map={i:max(row) for i,row in zip(nums,d['normalized_similarity']) if row and max(row)>=.9}
  combo_map={}
  for g in d['group4']:
   for i,lb in zip(g['numbers'],g['labels']):combo_map[i]=g['labels'].count(lb)/4
  ns=dict(np=np,frames=list(range(n)),features=f,adapt_nums=adapt,clip_map=clip_map,combo_map=combo_map,normalize=official_functions()['normalize'])
  exec(compile(code,'official_score_block','exec'),ns)
  np.testing.assert_allclose(d['scores'],[r['score'] for r in ns['final_scores']],rtol=1e-6,atol=1e-7)
  checks+=1
# Degenerate labels do not fabricate semantic matches; no adaptive duplicates.
s=stage1(np.zeros((28,1000),np.float32),288)
assert len(s['adaptive_numbers'])==len(set(s['adaptive_numbers']))
print(json.dumps(dict(passed=True,official_score_equivalence_cases=checks,degenerate_stage1=s),indent=2))
