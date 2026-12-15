import csv, json, os, glob, math, statistics
from collections import defaultdict

BASE='@@CATAFRAME_RUNS_ROOT@@/cataframe-full-benchmark-20261212'
ANN=BASE+'/data/cataract-101/cataract-101/annotations.csv'
VID=BASE+'/workspace/Code/meta/videos.csv'
FPS=25.0
TARGET={3:1,5:2,6:3,9:3,8:4}
NAMES={1:'Capsulorhexis',2:'Phaco',3:'I/A',4:'IOL',0:'Background'}
SPLITS={'val':sorted([288,295,350,810,846,847,856,883,896,921]),'test':[]}

def read_videos():
    out={}
    with open(VID,newline='') as f:
        for r in csv.DictReader(f):
            out[int(r['video_id'])]={'n_frames':int(r['n_frames']),'fps':float(r['fps'])}
    return out

def read_annotations():
    by=defaultdict(list)
    with open(ANN,newline='') as f:
        for row in csv.reader(f,delimiter=';'):
            if row[0]=='VideoID': continue
            by[int(row[0])].append((int(row[1]),int(row[2])))
    return by

def intervals_for(vid, ann, meta):
    rows=sorted(ann[vid])
    iv=[]
    for i,(frame,phase) in enumerate(rows):
        end=rows[i+1][0] if i+1<len(rows) else meta[vid]['n_frames']
        if end>frame:
            iv.append((frame,end,phase))
    return iv

def label_for(frame, ivs):
    for s,e,p in ivs:
        if s <= frame < e:
            return TARGET.get(p,0)
    return 0

def frames_from_selection(d):
    if 'selected_source_frame_indices' in d:
        return d['selected_source_frame_indices']
    if 'frame_indices' in d:
        return d['frame_indices']
    if 'actual_used_indices' in d:
        return d['actual_used_indices']
    if 'selected_unique_frame_indices' in d:
        return d['selected_unique_frame_indices']
    raise KeyError('no frame indices in '+str(d.get('method')))

def times_from_selection(d,frames,fps):
    if 'timestamps_sec' in d:
        return [float(x) for x in d['timestamps_sec']]
    return [x/fps for x in frames]

def percentile(xs,p):
    if not xs: return None
    ys=sorted(xs); k=(len(ys)-1)*p
    lo=math.floor(k); hi=math.ceil(k)
    if lo==hi: return ys[lo]
    return ys[lo]*(hi-k)+ys[hi]*(k-lo)

def method_specs():
    specs=[]
    # Current common-pool methods.
    for split in ('test','val'):
        specs += [
            dict(label='Uniform (common 1fps pool)', family='current_common_pool', split=split, method='uniform_common1fps', root='@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/selections', pattern='uniform_common1fps__{split}__vid{vid}.json'),
            dict(label='EFS-paper', family='current_common_pool', split=split, method='efs_paper', root='@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/selections', pattern='efs_paper__{split}__vid{vid}.json'),
        ]
    for split in ('test','val'):
        root='@@CATAFRAME_RUNS_ROOT@@/cataframe-videosum-20261213-r1/selections'
        for method,label in [('videosum_inception','VideoSum-Inception'),('videosum_uid','VideoSum-UID'),('videosum_scda','VideoSum-SCDA')]:
            specs.append(dict(label=label,family='current_common_pool',split=split,method=method,root=root,pattern=method+'__{split}__vid{vid}.json'))
    specs += [
        dict(label='PRISM (official-code fixedK adaptation)',family='current_common_pool',split='test',method='prism_official_qwen_fixedk',root='@@CATAFRAME_RUNS_ROOT@@/cataframe-prism-test91-20261213-r1/selections',pattern='prism_official_qwen_fixedk__{split}__vid{vid}.json'),
        dict(label='PRISM (official-code fixedK adaptation)',family='current_common_pool',split='val',method='prism_official_qwen_fixedk',root='@@CATAFRAME_RUNS_ROOT@@/cataframe-prism-rajpal-20261213-r1/selections',pattern='prism_official_qwen_fixedk__{split}__vid{vid}.json'),
    ]
    for split in ('test','val'):
        specs.append(dict(label='Ours (coverage Tree)',family='current_common_pool',split=split,method='coverage_tree',root='@@CATAFRAME_RUNS_ROOT@@/cataframe-uniform-tree-boundary-20261213-r1/selections',pattern='coverage_tree__{split}__vid{vid}.json'))
    # Historical 0.25fps whole-video methods; separate candidate protocol.
    hist=[('uniform0.25fps','Uniform 0.25fps (historical native pool)'),('ktv_stage1','DINO clustering / KTV Stage1 (historical)'),('qca_hf_blip','QCA (historical HF BLIP)'),('blip_topk_hf','BLIP Top-K (historical)')]
    for split in ('test','val'):
        for method,label in hist:
            specs.append(dict(label=label,family='historical_native_pool_025fps',split=split,method=method,root='@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-rel4-32b-20261212/results/'+split+'/'+method,pattern='video_{vid}/attempt_01/selection.json',method_in_job=True))
    return specs

def main():
    videos=read_videos(); ann=read_annotations()
    # Infer test list from videos not in val, sorted.
    SPLITS['test']=sorted(set(videos)-set(SPLITS['val']))
    specs=method_specs()
    phase_rows=[]; per_video=[]; summary_rows=[]; missing=[]; details=[]
    for sp in specs:
        vids=SPLITS[sp['split']]
        pv=[]; class_inst=defaultdict(list); class_selected=defaultdict(int); bg=0; total_k=0
        for vid in vids:
            p=os.path.join(sp['root'],sp['pattern'].format(split=sp['split'],vid=vid))
            if not os.path.exists(p):
                missing.append({'method':sp['method'],'split':sp['split'],'video_id':vid,'path':p,'reason':'selection file not found'})
                continue
            with open(p) as f: d=json.load(f)
            method_ok = (not sp.get('method_in_job')) or d.get('job',{}).get('method')==sp['method']
            if not method_ok:
                missing.append({'method':sp['method'],'split':sp['split'],'video_id':vid,'path':p,'reason':'method field mismatch'})
                continue
            frames=frames_from_selection(d)
            times=times_from_selection(d,frames,videos[vid]['fps'])
            if len(frames)!=len(times):
                missing.append({'method':sp['method'],'split':sp['split'],'video_id':vid,'path':p,'reason':'frame/time length mismatch'}); continue
            order=sorted(range(len(frames)),key=lambda i:(times[i],frames[i]))
            frames=[frames[i] for i in order]; times=[times[i] for i in order]
            ivs=intervals_for(vid,ann,videos)
            # instance coverage
            cov=[0]*len(ivs)
            labels=[]
            for fr in frames:
                lab=label_for(fr,ivs); labels.append(lab)
                for j,(s,e,ph) in enumerate(ivs):
                    if s <= fr < e: cov[j]+=1
            for j,(s,e,ph) in enumerate(ivs):
                cls=TARGET.get(ph,0)
                if cls: class_inst[cls].append(cov[j])
            counts=defaultdict(int)
            for lab in labels: counts[lab]+=1
            gaps=[b-a for a,b in zip(times,times[1:])]
            maxgap=max(gaps) if gaps else 0.0
            row={'method':sp['method'],'label':sp['label'],'family':sp['family'],'split':sp['split'],'video_id':vid,'actual_k':len(frames),'max_gap_sec':maxgap,'median_gap_sec':statistics.median(gaps) if gaps else 0.0}
            for cls in (1,2,3,4,0): row['selected_'+NAMES[cls]]=counts[cls]
            # Min coverage is across target instances in this video.
            target_cov=[cov[j] for j,(s,e,ph) in enumerate(ivs) if TARGET.get(ph,0)]
            row['min_target_instance_frames']=min(target_cov) if target_cov else None
            per_video.append(row); pv.append(row)
            total_k+=len(frames); bg+=counts[0]
            for cls in (1,2,3,4): class_selected[cls]+=counts[cls]
        if not pv:
            missing.append({'method':sp['method'],'split':sp['split'],'video_id':None,'path':sp['root'],'reason':'no usable videos'})
            continue
        maxgaps=[r['max_gap_sec'] for r in pv]
        row={'method':sp['method'],'label':sp['label'],'family':sp['family'],'split':sp['split'],'n_videos':len(pv),'mean_k':statistics.mean(r['actual_k'] for r in pv),'min_k':min(r['actual_k'] for r in pv),'max_k':max(r['actual_k'] for r in pv),'max_gap_median_sec':statistics.median(maxgaps),'max_gap_mean_sec':statistics.mean(maxgaps),'max_gap_p95_sec':percentile(maxgaps,0.95),'max_gap_max_sec':max(maxgaps),'background_selected':bg,'background_selected_pct':100*bg/total_k if total_k else None}
        for cls in (1,2,3,4):
            inst=class_inst[cls]; missed=sum(x==0 for x in inst)
            row[NAMES[cls]+'_instances']=len(inst)
            row[NAMES[cls]+'_missed']=missed
            row[NAMES[cls]+'_missed_pct']=100*missed/len(inst) if inst else None
            row[NAMES[cls]+'_selected']=class_selected[cls]
            row[NAMES[cls]+'_selected_pct']=100*class_selected[cls]/total_k if total_k else None
            row[NAMES[cls]+'_min_instance_frames']=min(inst) if inst else None
            row[NAMES[cls]+'_min_nonzero_instance_frames']=min((x for x in inst if x>0),default=None)
        total_inst=sum(len(class_inst[c]) for c in (1,2,3,4)); total_missed=sum(sum(x==0 for x in class_inst[c]) for c in (1,2,3,4))
        row['All target instances']=total_inst; row['All target missed']=total_missed; row['All target missed_pct']=100*total_missed/total_inst if total_inst else None
        row['All target selected']=sum(class_selected[c] for c in (1,2,3,4)); row['All target selected_pct']=100*sum(class_selected[c] for c in (1,2,3,4))/total_k if total_k else None
        all_inst=[x for c in (1,2,3,4) for x in class_inst[c]]
        row['All target min_instance_frames']=min(all_inst) if all_inst else None
        row['All target min_nonzero_instance_frames']=min((x for x in all_inst if x>0),default=None)
        summary_rows.append(row)
        # Add tidy phase rows.
        for cls in (1,2,3,4):
            inst=class_inst[cls]; missed=sum(x==0 for x in inst)
            phase_rows.append({'method':sp['method'],'label':sp['label'],'family':sp['family'],'split':sp['split'],'class_id':cls,'class':NAMES[cls],'instances':len(inst),'missed_instances':missed,'missed_pct':100*missed/len(inst) if inst else None,'selected_frames':class_selected[cls],'selected_pct':100*class_selected[cls]/total_k if total_k else None,'min_instance_frames':min(inst) if inst else None,'min_nonzero_instance_frames':min((x for x in inst if x>0),default=None)})
        phase_rows.append({'method':sp['method'],'label':sp['label'],'family':sp['family'],'split':sp['split'],'class_id':0,'class':'Background','instances':None,'missed_instances':None,'missed_pct':None,'selected_frames':bg,'selected_pct':100*bg/total_k if total_k else None,'min_instance_frames':None,'min_nonzero_instance_frames':None})
        details.append({'method':sp['method'],'label':sp['label'],'family':sp['family'],'split':sp['split'],'n_videos':len(pv),'source_root':sp['root'],'selection_pattern':sp['pattern']})
    result={'definitions':{
        'gt':'Cataract-101 annotations.csv phase starts; intervals [start,next start), final to n_frames',
        'mapping':{'3':'Capsulorhexis','5':'Phaco','6,9':'I/A','8':'IOL','others':'Background'},
        'missed_instance':'target GT interval contains zero selected source frames',
        'gap':'adjacent selected timestamps within each video; max_gap_sec is per-video maximum; aggregate median/mean/p95 are over per-video maxima',
        'historical_time':'actual_used_indices / video fps (25 fps) because historical selection JSON has no timestamps_sec',
        'candidate_protocol_warning':'current_common_pool and historical_native_pool_025fps have different candidate pools/K protocols; do not mix families in a strict controlled comparison'
    },'summary':summary_rows,'phase':phase_rows,'per_video':per_video,'missing':missing,'sources':details}
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
