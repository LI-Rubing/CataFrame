#!/usr/bin/env python3
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,csv,itertools,json,random,math
from collections import Counter,defaultdict
from pathlib import Path

SEED=20261213

def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--freeze',required=True,type=Path)
    ap.add_argument('--manifest',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args()
    F=json.loads(a.freeze.read_text())
    # Candidate details from parent manifest.
    cand=defaultdict(dict); bounds=defaultdict(list)
    with a.manifest.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['signal']!='global': continue
            if r['kind']=='candidate':
                vid=int(r['video_id']); pos=int(float(r['position']))
                cand[vid][pos]=(float(r['time_sec']),float(r['score']))
            elif r['kind']=='boundary' and r.get('top_fraction')=='0.1' and r.get('radius_sec')=='5.0':
                vid=int(r['video_id']); bounds[vid].append(float(r['time_sec']))
    rng=random.Random(SEED)
    all_records=[]; shortfalls=[]; top_stats=[]
    for vid_s,v in sorted(F['videos'].items(),key=lambda kv:int(kv[0])):
        vid=int(vid_s); n=v['n_candidates']; top_all=sorted(v['top_positions']); rest_all=sorted(v['rest_positions'])
        safe=lambda p:2<=p<=n-3
        top=sorted(p for p in top_all if safe(p))
        rest=sorted(p for p in rest_all if p%5==0 and safe(p))
        if len(top)<5: shortfalls.append(dict(video_id=vid,arm='top10',available=len(top),target=5))
        if len(rest)<5: shortfalls.append(dict(video_id=vid,arm='rest90',available=len(rest),target=5))
        # Enumerate valid Top10 5-subsets with >=5-position spacing.
        valid=[]
        for comb in itertools.combinations(top,5):
            if all(b-a>=5 for a,b in zip(comb,comb[1:])): valid.append(comb)
        if not valid:
            shortfalls.append(dict(video_id=vid,arm='top10',valid_subsets=0,target=5))
            continue
        chosen_top=rng.choice(valid)
        # Rest90 candidates on 5-position grid; exclude overlap near chosen Top10.
        blocked=set()
        for p in chosen_top:
            blocked.update(range(p-4,p+5))
        rest=[p for p in rest if p not in blocked]
        if len(rest)<5:
            shortfalls.append(dict(video_id=vid,arm='rest90_after_top_exclusion',available=len(rest),target=5))
        # Boundary status at ±5 sec.
        def near_boundary(p):
            t=cand[vid][p][0]
            return any(abs(t-b)<=5+1e-9 for b in bounds[vid])
        # Fixed score cutpoints from all safe rest grid candidates before top exclusion.
        scores=sorted(cand[vid][p][1] for p in rest_all if safe(p) and p%5==0)
        if len(scores)>=4:
            q1=scores[len(scores)//4]; med=scores[len(scores)//2]; q3=scores[3*len(scores)//4]
        else:
            q1=med=q3=None
        # Five mutually exclusive rest strata.
        strata=defaultdict(list)
        for p in rest:
            s=cand[vid][p][1]; b=near_boundary(p)
            if b and (med is None or s<med): strata['boundary_low'].append(p)
            elif b: strata['boundary_high'].append(p)
            elif q1 is not None and s<q1: strata['internal_q1'].append(p)
            elif q1 is not None and s<q3: strata['internal_q2_q3'].append(p)
            else: strata['internal_q4'].append(p)
        chosen_rest={}
        rest_inc={}
        for st in ['boundary_low','boundary_high','internal_q1','internal_q2_q3','internal_q4']:
            pool=strata[st]
            if not pool:
                shortfalls.append(dict(video_id=vid,arm='rest90',stratum=st,available=0,target=1))
                continue
            p=rng.choice(pool); chosen_rest[st]=p; rest_inc[p]=1/len(pool)
        # Exact Top inclusion probabilities from enumerated valid subsets.
        top_inc=Counter()
        for comb in valid:
            for p in comb: top_inc[p]+=1
        top_prob={p:top_inc[p]/len(valid) for p in top}
        # Records.
        for p in chosen_top:
            t,s=cand[vid][p]
            all_records.append(dict(video_id=vid,arm='top10',position=p,time_sec=t,score=s,boundary_near_5sec=near_boundary(p),stratum='top10_srs',inclusion_probability=top_prob[p]))
        for st,p in chosen_rest.items():
            t,s=cand[vid][p]
            all_records.append(dict(video_id=vid,arm='rest90',position=p,time_sec=t,score=s,boundary_near_5sec=near_boundary(p),stratum=st,inclusion_probability=rest_inc[p]))
        top_stats.append(dict(video_id=vid,top_candidates=len(top),valid_top_subsets=len(valid),selected_top=list(chosen_top),rest_grid_before_exclusion=len(rest_all),rest_grid_after_exclusion=len(rest),rest_strata_population={k:len(v) for k,v in strata.items()}))
    # Randomize blind IDs independent of arm/content.
    order=list(range(len(all_records))); rng.shuffle(order)
    public=[]; private=[]
    for num,idx in enumerate(order,1):
        x=all_records[idx]; bid=f'C{num:03d}'
        public.append(dict(blind_id=bid,video_id=x['video_id'],inclusion_probability=x['inclusion_probability']))
        private.append(dict(blind_id=bid,**x))
    out=a.out
    (out/'review_blind').mkdir(parents=True,exist_ok=True)
    (out/'private').mkdir(parents=True,exist_ok=True)
    (out/'outputs').mkdir(parents=True,exist_ok=True)
    dump(out/'private/C100_SAMPLING_KEY.json',private)
    dump(out/'outputs/C100_PUBLIC_SAMPLE_MANIFEST.json',public)
    fields=['blind_id','video_id','inclusion_probability']
    with (out/'outputs/C100_PUBLIC_SAMPLE_MANIFEST.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(public)
    # Blank annotations, explicitly unreviewed.
    annfields=['blind_id','reviewer_type','reviewer','instrument_entry_exit','instrument_change','instrument_tissue_interaction_change','sustained_similar_operation','no_visible_instrument','view_motion','blur_occlusion','reflection_bubbles','uncertain','notes','review_status']
    blank=[]
    for x in public:
        blank.append({k:'' for k in annfields}|{'blind_id':x['blind_id'],'review_status':'unreviewed'})
    with (out/'review_blind/annotations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=annfields);w.writeheader();w.writerows(blank)
    summary=dict(seed=SEED,target_per_video={'top10':5,'rest90':5},n_records=len(all_records),n_videos=len(F['videos']),n_top=sum(x['arm']=='top10' for x in all_records),n_rest=sum(x['arm']=='rest90' for x in all_records),shortfalls=shortfalls,top_stats=top_stats)
    dump(out/'outputs/C100_SAMPLING_SUMMARY.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='top_stats'},indent=2))
    print('WROTE',out/'outputs/C100_SAMPLING_SUMMARY.json')

if __name__=='__main__':main()
