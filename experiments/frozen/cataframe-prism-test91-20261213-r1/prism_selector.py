"""Official PRISM code extraction and explicitly documented fixed-K adapter."""
import ast
import random
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = dict(version='prism_official_qwen_fixedk_r1', threshold=30., penalty=1.,
              neighbor=3, segment_size=10, clip_threshold=.9, seed=20261213)

def official_functions():
    import ruptures as rpt
    tree = ast.parse((ROOT/'official/main_act.py').read_text())
    keep = {'compute_feature_differences', 'select_frames', 'map_frames_bidirectional', 'normalize'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    ns = dict(np=np, rpt=rpt)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'official/main_act.py', 'exec'), ns)
    return ns

def stage1(features, vid):
    f = np.asarray(features, dtype=np.float32)
    ns = official_functions()
    diffs = ns['compute_feature_differences'](f)
    thr = set(i+1 for i,d in enumerate(diffs) if d>CONFIG['threshold'])
    pelt = set(ns['select_frames'](diffs, method='pelt')) if len(diffs)>=2 else set()
    nums = ns['map_frames_bidirectional'](thr,pelt,neighbor_threshold=3)
    rng = random.Random(CONFIG['seed']+int(vid))
    segments = []
    for s in range(0,len(nums),10):
        group=nums[s:s+10]
        d=np.linalg.norm(np.diff(f[np.asarray(group)-1],axis=0),axis=1)
        segments.append(dict(numbers=group,differences=d.tolist(),mean=float(d.mean()) if len(d) else None))
    means=[g['mean'] for g in segments if g['mean'] is not None]
    median=float(np.median(means)) if means else 0.
    adaptive=[]
    for g in segments:
        group=g['numbers']
        if len(group)<2:chosen=group
        elif g['mean']>median:chosen=[group[int(i)] for i in sorted(np.argsort(g['differences'])[-2:])]
        else:chosen=[rng.choice(group)]
        g['chosen']=chosen;adaptive.extend(chosen)
    assert len(adaptive)==len(set(adaptive))
    return dict(filtered_numbers=nums,adaptive_numbers=adaptive,pelt_numbers=sorted(pelt),
                threshold_numbers=sorted(thr),group_median=median,groups=segments)

def scores_and_selection(features, stage, cosine, labels, k):
    f=np.asarray(features,dtype=np.float32);n=len(f)
    nums=stage['filtered_numbers'];adapt=stage['adaptive_numbers']
    cosine=np.asarray(cosine,dtype=np.float32)
    assert cosine.shape==(len(nums),len(labels))
    norm=np.zeros_like(cosine)
    if len(labels):
        norm=(cosine-cosine.min(axis=1,keepdims=True))/(np.ptp(cosine,axis=1,keepdims=True)+1e-8)
    clip_map={};label_map={};accepted=[]
    for i,num in enumerate(nums):
        if len(labels) and float(norm[i].max())>=.9:
            j=int(np.argmax(norm[i]));clip_map[num]=float(norm[i,j]);label_map[num]=labels[j];accepted.append(num)
    combo={};groups=[]
    for s in range(0,len(adapt),4):
        g=sorted(adapt)[s:s+4]
        if len(g)<4:break
        lbs=[label_map.get(i) for i in g]
        for i,lb in zip(g,lbs):combo[i]=lbs.count(lb)/4.
        groups.append(dict(numbers=g,labels=lbs))
    diff=np.linalg.norm(np.diff(f,axis=0),axis=1)
    diff=np.r_[diff,diff[-1]] if len(diff) else np.zeros(n)
    channels=np.zeros((n,4),dtype=np.float64)
    channels[:,0]=(diff-diff.min())/(np.ptp(diff)+1e-8)
    for s in range(0,n,10):
        d=diff[s:s+10];den=float(np.ptp(d))
        for i in range(s,min(s+10,n)):
            if i+1 in adapt and den>=1e-8:channels[i,1]=(diff[i]-d.min())/den
    for i in range(n):channels[i,2]=clip_map.get(i+1,0.);channels[i,3]=combo.get(i+1,0.)
    score=channels.mean(axis=1)
    pos=sorted(sorted(range(n),key=lambda i:(-score[i],i))[:k])
    assert len(pos)==len(set(pos))==k and k%2==0
    return pos,dict(channels=channels.tolist(),scores=score.tolist(),cosine=cosine.tolist(),
        normalized_similarity=norm.tolist(),semantic_numbers=accepted,group4=groups,
        best_labels={str(i):lb for i,lb in label_map.items()},labels=labels,
        natural_semantic_k=len(accepted),selected_unanchored=sum(i+1 not in clip_map for i in pos))
