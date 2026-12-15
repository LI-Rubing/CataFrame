import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import pathlib,json,hashlib,csv,shutil,collections,itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
R=pathlib.Path(__file__).resolve().parent
E=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-chapter3-evidence-20261212-r1')
F=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache')
POOL=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212/exported_1fps_jpegs')
P=json.loads((R/'FROZEN_PROTOCOL.json').read_text());rng=np.random.default_rng(P['seed'])
for d in ['data','manifests','figures','review_blind','private','provenance','e2_reused']:(R/d).mkdir(exist_ok=True)
def dump(p,x):
 pathlib.Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist()))
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def norm(a):
 assert np.isfinite(a).all()
 n=np.linalg.norm(a,axis=-1,keepdims=True);assert (n>1e-8).all()
 return a/n
GT=json.loads((E/'audit/gt_all_annotated_intervals.json').read_text())
V=json.loads((E/'manifests/val10_manifest.json').read_text())['videos']
for p in [E/'audit/gt_all_annotated_intervals.json',E/'audit/gt_structure.csv',E/'FROZEN_PROTOCOL.json',E/'manifests/val10_manifest.json']:
 shutil.copy2(p,R/'provenance'/p.name)
for p in (E/'reports').glob('E2_*/*'):
 if p.is_file():shutil.copy2(p,R/'e2_reused'/p.name)
for x in ['feature_worker.py','common.py']:
 shutil.copy2(pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1')/x,R/'provenance'/('cache_'+x))
features={};audit=[];pair_rows=[];local_maps=[];change_rows=[];bound_rows=[];samples=[];context=[];review=[];keys=[];supports=[]
# Test geometry with coordinate-coded tensor, independent explicit slicing.
a=np.arange(16*16).reshape(1,16,16,1)
b=a.reshape(1,4,4,4,4,1).mean(axis=(2,4))
assert all(b[0,y,x,0]==a[0,y*4:y*4+4,x*4:x*4+4,0].mean() for y in range(4) for x in range(4))
def addpairs(vid,kind,inst1,inst2,ii,jj,t,g,p,sub=''):
 n=len(ii)
 if not n:return
 sel=rng.choice(n,min(80,n),replace=False)
 for z in sel:
  i,j=int(ii[z]),int(jj[z]);co=np.sum(p[i]*p[j],axis=-1);cg=float(np.dot(g[i],g[j]))
  # Sensitivity uses maximum mean cosine of 9 one-cell shifts; no change to primary.
  aligned=[]
  for dy in [-1,0,1]:
   for dx in [-1,0,1]:
    ya,yb=max(0,dy),max(0,-dy);xa,xb=max(0,dx),max(0,-dx)
    aligned.append(float(np.sum(p[i,ya:ya+4-abs(dy),xa:xa+4-abs(dx)]*p[j,yb:yb+4-abs(dy),xb:xb+4-abs(dx)],axis=-1).mean()))
  row=dict(video_id=vid,kind=kind,sub=sub,instance_a=inst1['source_instance'],instance_b=inst2['source_instance'],phase_a=inst1['original_phase'],phase_b=inst2['original_phase'],position_a=i,position_b=j,time_a=float(t[i]),time_b=float(t[j]),lag_sec=float(t[j]-t[i]),population_n=n,inclusion_probability=min(80,n)/n,cls_cos=cg,local_median=float(np.median(co)),local_q90=float(np.quantile(co,.9)),local_mean=float(co.mean()),aligned_local_mean=max(aligned))
  pair_rows.append(row);local_maps.append(1-co)
for v in V:
 vid=v['video_id'];fd=F/f'val_vid_{vid}';meta=json.loads((fd/'meta.json').read_text());idx=np.asarray(meta['frame_indices']);t=idx/v['fps'];n=len(idx)
 assert len(np.unique(idx))==n and np.all(np.diff(idx)>0)
 g=norm(np.load(fd/'dino_cls.npy').astype('float32'));raw=np.load(fd/'dino_patch.npy',mmap_mode='r');assert raw.shape[:3]==(n,16,16)
 p=norm(np.asarray(raw,dtype='float32').reshape(n,4,4,4,4,raw.shape[-1]).mean(axis=(2,4)))
 for y in range(4):
  for x in range(4):assert np.allclose(p[:,y,x],norm(np.asarray(raw[:,y*4:y*4+4,x*4:x*4+4],dtype='float32').mean(axis=(1,2))),atol=2e-6)
 assert len(g)==n
 poolmeta=json.loads((POOL/f'vid_{vid}'/'meta.json').read_text());assert meta['frame_indices']==poolmeta['frame_indices']
 poolimg=Image.open(POOL/f'vid_{vid}'/'0000.jpg');assert poolimg.size==(256,192)
 audit.append(dict(video_id=vid,n_candidates=n,cls_shape=str(g.shape),patch_shape=str(raw.shape),pooled_shape=str(p.shape),finite=True,explicit_spatial_pool_test=True,native_fps=v['fps'],cache_dt_min=np.diff(t).min(),cache_dt_max=np.diff(t).max(),exact_1s_edges=int(np.isclose(np.diff(t),1,atol=1e-6,rtol=0).sum()),excluded_non1s_edges=int((~np.isclose(np.diff(t),1,atol=1e-6,rtol=0)).sum()),meta_sha256=sha(fd/'meta.json'),cls_sha256=sha(fd/'dino_cls.npy'),patch_sha256=sha(fd/'dino_patch.npy'),video_sha256=v['sha256'],jpg_resolution=str(poolimg.size)))
 shutil.copy2(fd/'meta.json',R/'provenance'/f'vid{vid}_meta.json')
 np.savez_compressed(R/'data'/f'pooled_vid{vid}.npz',cls=g,local=p,t=t,source_indices=idx)
 features[vid]=(t,g,p)
 inst=[x for x in GT[str(vid)] if x['class_id']]
 pos={x['source_instance']:np.flatnonzero((t>=x['start_sec'])&(t<x['end_sec'])) for x in inst}
 for x in inst:
  ids=pos[x['source_instance']];ii,jj=np.triu_indices(len(ids),1);ii,jj=ids[ii],ids[jj];dt=t[jj]-t[ii]
  for k,m in [('adjacent',(dt>=.95)&(dt<=1.05)),('far',dt>=30),('same_for_match',np.ones(len(dt),bool))]:addpairs(vid,k,x,x,ii[m],jj[m],t,g,p)
  for lag in [1,2,5,10,30]:
   m=np.abs(dt-lag)<=.15;addpairs(vid,'decay',x,x,ii[m],jj[m],t,g,p,str(lag))
  # Exact equal-duration strata, SRS one unique cached frame in each nonempty stratum.
  for k in range(8):
   lo=x['start_sec']+(x['end_sec']-x['start_sec'])*k/8;hi=x['start_sec']+(x['end_sec']-x['start_sec'])*(k+1)/8
   eligible=ids[(t[ids]>=lo)&(t[ids]<hi)]
   if not len(eligible):continue
   z=int(rng.choice(eligible));samples.append(dict(id=f's{vid}_{x["source_instance"]}_{k}',video_id=vid,instance=x['source_instance'],original_phase=x['original_phase'],class_id=x['class_id'],stratum=k,stratum_population=len(eligible),inclusion_probability=1/len(eligible),position=z,source_frame=int(idx[z]),time_sec=float(t[z]),image_path=str(POOL/f'vid_{vid}'/f'{z:04d}.jpg')))
 for a,b in itertools.combinations(inst,2):
  ia,ib=pos[a['source_instance']],pos[b['source_instance']];ii,jj=np.repeat(ia,len(ib)),np.tile(ib,len(ia))
  kind='recurrence' if a['original_phase']==b['original_phase'] else 'different'
  addpairs(vid,kind,a,b,ii,jj,t,g,p)
 # True transitions only, contiguous original labels (all 10 phases), no taxonomy collapse.
 bounds=[b['start_sec'] for a,b in zip(GT[str(vid)],GT[str(vid)][1:]) if a['end_frame']==b['start_frame'] and a['original_phase']!=b['original_phase']]
 edges=np.flatnonzero(np.isclose(np.diff(t),1,atol=1e-6,rtol=0));ct=(t[edges]+t[edges+1])/2
 sig={'global':1-np.sum(g[edges]*g[edges+1],axis=-1),'local':np.median(1-np.sum(p[edges]*p[edges+1],axis=-1),axis=(1,2))}
 tops={}
 for signal,s in sig.items():
  order=np.lexsort((edges,-s))
  for frac in [.1,.2]:
   k=int(np.ceil(len(edges)*frac));sel=order[:k];tops[signal,frac]=set(edges[sel].tolist())
   for radius in [2,5,10]:
    hit=np.abs(ct[:,None]-np.asarray(bounds)[None,:])<=radius;union=hit.any(1);success=hit[sel].any(0)
    base=float(union.mean());precision=float(union[sel].mean())
    # Hypergeometric probability of covering each boundary under uniform equal-k candidate sample.
    import math
    def miss(m):
     if len(edges)-m<k:return 0.
     return float(np.exp(sum(np.log1p(-m/(len(edges)-j)) for j in range(k))))
    random_cov=float(np.mean([1-miss(int(m)) for m in hit.sum(0)]))
    bound_rows.append(dict(video_id=vid,signal=signal,top_fraction=frac,radius_sec=radius,n_candidates=len(edges),n_selected=k,n_boundaries=len(bounds),n_supported_boundaries=int((hit.sum(0)>0).sum()),n_boundary_opportunities=int(union.sum()),selected_near_boundary=int(union[sel].sum()),boundary_precision=precision,random_precision=base,precision_enrichment=precision/base if base else np.nan,boundary_coverage=float(success.mean()),random_equal_count_coverage=random_cov,coverage_enrichment=float(success.mean())/random_cov if random_cov else np.nan,interior_high=int((~union[sel]).sum())))
    for bi,bv in enumerate(bounds):change_rows.append(dict(kind='boundary',video_id=vid,signal=signal,top_fraction=frac,radius_sec=radius,time_sec=bv,opportunities=int(hit[:,bi].sum()),covered=bool(success[bi])))
  for z,e in enumerate(edges):change_rows.append(dict(kind='candidate',video_id=vid,signal=signal,position=int(e),time_sec=float(ct[z]),score=float(s[z]),top10=int(e) in tops[signal,.1],top20=int(e) in tops[signal,.2]))
 # Nonoverlapping preassigned seven-position event blocks, strata are disjoint.
 centers=[c for c in range(3,n-3,7) if c in set(edges.tolist())]
 strata={'G':[c for c in centers if c in tops['global',.2]],'L':[c for c in centers if c not in tops['global',.2] and c in tops['local',.2]],'O':[c for c in centers if c not in tops['global',.2] and c not in tops['local',.2]]}
 kl=min(2,len(strata['L']));kg=min(4-kl,len(strata['G']));ko=5-kl-kg
 for st,k in [('G',kg),('L',kl),('O',ko)]:
  assert len(strata[st])>=k,(vid,st,len(strata[st]))
  for c in rng.choice(strata[st],k,False):keys.append(dict(video_id=vid,position=int(c),stratum=st,population=len(strata[st]),inclusion_probability=k/len(strata[st]),time_sec=float(t[c]),window_positions=[int(c)-2,int(c),int(c)+2]))
 # 2 distinct target original instances per video; center uniformly from their frozen samples.
 eligible=[x for x in inst if any(s['video_id']==vid and s['instance']==x['source_instance'] for s in samples)]
 for q in rng.choice(len(eligible),2,False):
  x=eligible[q];ss=[s for s in samples if s['video_id']==vid and s['instance']==x['source_instance']];s=ss[int(rng.integers(len(ss)))];c=s['position'];positions=[max(0,c-2),c,min(n-1,c+2)]
  context.append(dict(id='ctx_'+s['id'],center_id=s['id'],video_id=vid,instance=x['source_instance'],positions=positions,source_frames=idx[positions].tolist(),times=t[positions].tolist(),class_id=x['class_id'],inclusion_probability=2/len(eligible)/len(ss),image_paths=[str(POOL/f'vid_{vid}'/f'{z:04d}.jpg') for z in positions]))
 print('CPU_CACHE_VIDEO_COMPLETE',vid,n,flush=True)
# Freeze all samples before computing comparative summaries.
df=pd.DataFrame(pair_rows);df['lag_bin']=(df.lag_sec//5).astype(int)
df.to_csv(R/'manifests/frame_pairs.csv',index=False)
np.save(R/'data/pair_local_distance_maps.npy',np.asarray(local_maps,dtype='float32'))
pd.DataFrame(samples).to_csv(R/'private/single_frame_gt_key.csv',index=False)
dump(R/'manifests/single_frame_samples.json',samples);dump(R/'manifests/context20.json',context)
pd.DataFrame(audit).to_csv(R/'data/cache_coverage.csv',index=False)
pd.DataFrame(bound_rows).to_csv(R/'data/boundary_enrichment_by_video.csv',index=False)
pd.DataFrame(change_rows).to_csv(R/'private/change_candidates_and_boundaries.csv',index=False)
# Blind identifiers randomized independently of content, no source ID/time/rank or GT in pages.
order=rng.permutation(len(keys));blank=[];private=[]
for num,z in enumerate(order,1):
 x=keys[z];bid=f'B{num:03d}';im=Image.new('RGB',(768,216),'white');d=ImageDraw.Draw(im);d.text((8,2),bid,fill='black')
 for j,c in enumerate(x['window_positions']):im.paste(Image.open(POOL/f'vid_{x["video_id"]}'/f'{c:04d}.jpg').convert('RGB'),(j*256,24))
 im.save(R/'review_blind'/f'{bid}.jpg');private.append(dict(blind_id=bid,**x));blank.append(dict(blind_id=bid,reviewer='',reviewer_qualification='',visible_operation_change='',instrument_entry_exit='',tissue_action='',reflection='',bubbles='',blur='',view_displacement='',other_quality_or_view_change='',coexisting_factors='',instrument_visibility='',instrument_tissue_interaction='',occlusion='',uncertain='',notes='',review_status='unreviewed'))
pd.DataFrame(blank).to_csv(R/'review_blind/annotations.csv',index=False);dump(R/'private/review_sampling_key.json',private)
html='<meta charset="utf-8"><h1>Blind event review — unreviewed</h1><p>Each row shows before / center / after. Multiple labels may coexist. Do not infer clinical importance; enter uncertainty. No human review has yet been performed.</p>'+''.join(f'<p>{x["blind_id"]}</p><img src="{x["blind_id"]}.jpg"><hr>' for x in blank)
(R/'review_blind/index.html').write_text(html)
# Matched lag distributions within video, deterministic SRS; comparison membership stays explicit.
matched=[]
for comparison,other in [('same_vs_different','different'),('same_vs_recurrence','recurrence')]:
 for vid in P['videos']:
  a=df[(df.video_id==vid)&df.kind.isin(['same_for_match',other])]
  bins=sorted(set(a[a.kind=='same_for_match'].lag_bin)&set(a[a.kind==other].lag_bin))
  for lag in bins:
   aa=a[(a.kind=='same_for_match')&(a.lag_bin==lag)];bb=a[(a.kind==other)&(a.lag_bin==lag)];k=min(len(aa),len(bb))
   for sub in [aa,bb]:
    take=sub.iloc[rng.choice(len(sub),k,False)].copy();take['comparison']=comparison;take['matched_inclusion_probability']=k/len(sub);matched.append(take)
  for kind in ['same_for_match',other]:
   sub=a[a.kind==kind];supports.append(dict(comparison=comparison,video_id=vid,kind=kind,available_pairs=len(sub),common_lag_bins=str(bins),available_lag_min=sub.lag_sec.min(),available_lag_max=sub.lag_sec.max(),common_pairs=int(sub.lag_bin.isin(bins).sum())))
md=pd.concat(matched,ignore_index=True);md.to_csv(R/'manifests/lag_matched_pairs.csv',index=False);pd.DataFrame(supports).to_csv(R/'data/lag_matching_support.csv',index=False)
# Hierarchy: per-instance(pair) quantiles -> equal phase(pair) -> equal video.
metrics=['cls_cos','local_median','local_q90','local_mean','aligned_local_mean']
def summaries(data,groups):
 rows=[]
 for key,ss in data.groupby(groups):
  if not isinstance(key,tuple):key=(key,)
  dd=dict(zip(groups,key));dd.update(n_pairs=len(ss),n_instances=len(set(zip(ss.video_id,ss.instance_a))),n_videos=ss.video_id.nunique())
  for metric in metrics:
   for q,name in [(.5,'median'),(.9,'q90')]:
    ins=ss.groupby(['video_id','phase_a','phase_b','instance_a','instance_b'])[metric].quantile(q)
    phases=ins.groupby(level=[0,1,2]).mean();videos=phases.groupby(level=0).mean();vals=videos.values
    boot=np.random.default_rng(P['seed']).choice(vals,(2000,len(vals)),True).mean(1)
    dd[metric+'_'+name]=float(vals.mean());dd[metric+'_'+name+'_lo']=float(np.quantile(boot,.025));dd[metric+'_'+name+'_hi']=float(np.quantile(boot,.975))
  rows.append(dd)
 return pd.DataFrame(rows)
summary=summaries(df[df.kind.isin(['adjacent','far','different','recurrence'])],['kind']);summary.to_csv(R/'data/pair_summary_cluster_ci.csv',index=False)
video=summaries(df,['kind','sub','video_id']);video.to_csv(R/'data/pair_per_video.csv',index=False)
decay=summaries(df[df.kind=='decay'],['sub']);decay.to_csv(R/'data/decay_counts_and_ci.csv',index=False)
ms=summaries(md,['comparison','kind']);ms.to_csv(R/'data/lag_matched_summary.csv',index=False)
# Paired video effects for matched sets; no extrapolation to unsupported videos.
effects=[]
for comp,dd in md.groupby('comparison'):
 other='different' if comp=='same_vs_different' else 'recurrence'
 for vid,sub in dd.groupby('video_id'):
  st=summaries(sub,['kind']).set_index('kind')
  effects.append(dict(comparison=comp,video_id=vid,**{m:float(st.loc['same_for_match',m+'_median']-st.loc[other,m+'_median']) for m in metrics},n_pairs=len(sub),lag_min=sub.lag_sec.min(),lag_max=sub.lag_sec.max()))
ef=pd.DataFrame(effects);ef.to_csv(R/'data/lag_matched_video_effects.csv',index=False)
ci=[]
for comp,dd in ef.groupby('comparison'):
 for m in metrics:
  vals=dd[m].values;boot=np.random.default_rng(P['seed']).choice(vals,(2000,len(vals)),True).mean(1);ci.append(dict(comparison=comp,metric=m,n_videos=len(vals),effect=vals.mean(),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
pd.DataFrame(ci).to_csv(R/'data/lag_matched_effect_cluster_ci.csv',index=False)
# Figures: distribution is video/phase balanced via weighted ECDF; bands from cluster statistics.
fig,axs=plt.subplots(1,2,figsize=(10,3.8))
for kind,ss in df[df.kind.isin(['adjacent','far','different','recurrence'])].groupby('kind'):
 counts=ss.groupby(['video_id','phase_a','phase_b','instance_a','instance_b']).size()
 ninst=counts.groupby(level=[0,1,2]).size();nphase=ninst.groupby(level=0).size();nv=ss.video_id.nunique()
 weights=np.array([1/(nv*nphase[v]*ninst.loc[(v,a,b)]*counts.loc[(v,a,b,i,j)]) for v,a,b,i,j in zip(ss.video_id,ss.phase_a,ss.phase_b,ss.instance_a,ss.instance_b)])
 for ax,m in zip(axs,['cls_cos','local_median']):
  order=np.argsort(ss[m].values);ax.plot(ss[m].values[order],np.cumsum(weights[order])/weights.sum(),label=kind)
for ax,m in zip(axs,['CLS cosine','4x4 local median cosine']):ax.set(xlabel=m,ylabel='Balanced cumulative probability');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(R/'figures/pair_distributions.png',dpi=180);fig.savefig(R/'figures/pair_distributions.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(6,4));decay['sec']=decay['sub'].astype(int);decay=decay.sort_values('sec')
for m,label in [('cls_cos','CLS'),('local_median','Local median')]:
 ax.errorbar(decay.sec,decay[m+'_median'],yerr=[decay[m+'_median']-decay[m+'_median_lo'],decay[m+'_median_hi']-decay[m+'_median']],marker='o',label=label)
ax.set(xlabel='Within-instance lag (seconds)',ylabel='Balanced cosine; video-cluster 95% CI');ax.legend();fig.tight_layout();fig.savefig(R/'figures/decay.png',dpi=180);fig.savefig(R/'figures/decay.pdf');plt.close(fig)
fig,axs=plt.subplots(1,4,figsize=(11,3))
for ax,kind in zip(axs,['adjacent','far','different','recurrence']):
 ss=df[df.kind==kind];maps=np.asarray(local_maps)[ss.index]
 # Equal instance(pair), then original phase(pair), then video; no pooled-frame heatmap.
 tmp=[]
 for _,inds in ss.groupby(['video_id','phase_a','phase_b','instance_a','instance_b']).groups.items():tmp.append((*_,np.mean(np.asarray(local_maps)[list(inds)],axis=0)))
 byphase=collections.defaultdict(list)
 for v,a,b,i,j,m in tmp:byphase[v,a,b].append(m)
 byvideo=collections.defaultdict(list)
 for (v,a,b),mm in byphase.items():byvideo[v].append(np.mean(mm,axis=0))
 avg=np.mean([np.mean(mm,axis=0) for mm in byvideo.values()],axis=0)
 im=ax.imshow(avg,vmin=0,vmax=.5,cmap='magma');ax.set_title(kind);ax.set_xticks([]);ax.set_yticks([])
fig.colorbar(im,ax=axs,label='Mean corresponding-cell cosine distance',shrink=.7);fig.savefig(R/'figures/local_distance_maps.png',dpi=180,bbox_inches='tight');plt.close(fig)
bd=pd.DataFrame(bound_rows);bs=[]
for key,dd in bd.groupby(['signal','top_fraction','radius_sec']):
 row=dict(zip(['signal','top_fraction','radius_sec'],key));row['n_videos']=len(dd)
 for m in ['boundary_precision','boundary_coverage','random_precision','random_equal_count_coverage','precision_enrichment','coverage_enrichment']:
  vals=dd[m].values;boot=np.random.default_rng(P['seed']).choice(vals,(2000,len(vals)),True).mean(1);row[m]=vals.mean();row[m+'_lo']=np.quantile(boot,.025);row[m+'_hi']=np.quantile(boot,.975)
 bs.append(row)
bs=pd.DataFrame(bs);bs.to_csv(R/'data/boundary_enrichment_cluster_ci.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for (sig,frac),dd in bs.groupby(['signal','top_fraction']):
 for ax,m in zip(axs,['precision_enrichment','coverage_enrichment']):ax.errorbar(dd.radius_sec,dd[m],yerr=[dd[m]-dd[m+'_lo'],dd[m+'_hi']-dd[m]],marker='o',label=f'{sig} top{frac:.0%}')
for ax,m in zip(axs,['Boundary precision / equal-count random','Boundary coverage / equal-count random']):ax.axhline(1,color='gray',ls='--');ax.set(xlabel='Original-GT boundary radius (s)',ylabel=m);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(R/'figures/boundary_enrichment.png',dpi=180);fig.savefig(R/'figures/boundary_enrichment.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,comp in zip(axs,['same_vs_different','same_vs_recurrence']):
 dd=ef[ef.comparison==comp]
 for m in ['cls_cos','local_median']:ax.plot(dd.video_id.astype(str),dd[m],marker='o',label=m)
 ax.axhline(0,color='gray',ls='--');ax.set(title=comp,ylabel='Same-instance minus comparison cosine');ax.tick_params(axis='x',rotation=60);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(R/'figures/per_video_effects.png',dpi=180);plt.close(fig)
# Minimal report; numerical tables copied verbatim from computed CSVs.
def table(d):return d.to_string(index=False,float_format=lambda v:f'{v:.4f}')
text='''# 第四章：视频证据结构分析（结果草稿）\n\n本章限定 val10 描述性分析，不比较选帧算法，不调参数。旧 E3/E4/E5 仍保留原目录，未作为本章主线。\n\n## 4.1 压缩预算与恢复能力\n\n复用 E2 四预算曲线及54实例原始覆盖/匹配数据，见 e2_reused。阶段区间内采到帧仅表示采样覆盖；同类IoU一对一匹配表示VLM恢复实例，两者不能互换。Segmental F1同时受分类、漏检、碎片化和边界影响，F1@50下降不能直接归因于边界误差。原阶段真正重现4实例、3视频；映射6/9合并后14个表观重复不作为同操作重现证据。\n\n## 4.2 画面差异结构\n\n缓存由 facebook/dinov2-small 冻结版本提取，原图256×192先经过其AutoImageProcessor；CLS与16×16 patch为FP16储存的归一化last_hidden_state，分析转float32。空间汇聚使用正确的(2,4)轴，逐格与显式4×4切片核对；不沿用旧(3,5)代码。缓存有限值、非零范数、帧索引和来源hash见cache_coverage.csv。没有重抽GPU特征。局部表示没有器械ROI标注，不能解释为器械特征。\n\n下表为实例→原阶段→视频等权的统计；local_median/local_q90指每对帧16格余弦的中位数/Q90，表后缀median/q90指帧对分布的分位数。区间按视频聚类bootstrap，重现组只有3视频，区间仅描述此小样本，不作总体推断。\n\n```\n'''+table(summary[['kind','n_pairs','n_instances','n_videos','cls_cos_median','cls_cos_q90','local_median_median','local_q90_median']])+'''\n```\n\n同/跨阶段的时间间隔按视频内5秒bin匹配，可匹配范围与未匹配数量见lag_matching_support.csv。5秒bin仍有bin内时间差、阶段位置、器械/视野、阶段持续时长和患者差异等混杂；匹配样本并非原始全集，分层抽样概率可核对。位移对齐只列敏感性分析；最大化位移余弦有乐观偏差，不能替换主定义。\n\n```\n'''+table(pd.DataFrame(ci))+'''\n```\n\n相似度衰减每点有效视频、实例、帧对数：\n\n```\n'''+table(decay[['sub','n_videos','n_instances','n_pairs','cls_cos_median','local_median_median']])+'''\n```\n\n相似度仅描述冗余候选，不足以证明删除安全。全局与局部的尺度/分位统计不同，不能直接用数值高低宣布局部优越。\n\n## 4.3 高变化帧来源\n\n仅用相邻缓存中原生索引差恰好25帧的1秒帧对；非1秒边排除并逐视频报告，候选覆盖存在稀疏空隙。局部用对应格距离中位数，全局用CLS余弦距离，均独立排名。Top10/20%是诊断阈值；边界为所有原阶段连续真实转换，不含人工合并边界或首尾端点。precision基线按候选落入边界邻域并集的机会归一；coverage随机基线用不放回等量抽样的超几何期望，避免将大量内部候选视为失败。\n\n```\n'''+table(bs[['signal','top_fraction','radius_sec','boundary_precision','random_precision','precision_enrichment','boundary_coverage','random_equal_count_coverage','coverage_enrichment']])+'''\n```\n\nreview_blind提供50个不重叠事件短窗（每视频5个），前/中/后三帧及逐项CSV；抽样概率与分层来源放在private隐藏键中。它是固定稀疏事件块上的分层样本，不能用50例类别比例代表全集。尚无真实审阅者完成，字段为空；未做自动/代理视觉分类。可多标签：可见操作变化、器械进出、组织动作、反光、气泡、模糊、视野位移、共存、不确定。气泡/冲洗液不能预先判为无临床价值，临床重要性需有资质者判断。\n\n## 4.4 固定32B阶段内可辨性（待推理）\n\n已冻结54个原实例每例8个等时间分层唯一帧，样本见single_frame_samples.json；20个同中心单帧/三图上下文配对另表。未找到完全可比的既有32B单帧中性prompt回答，8B及整视频回答不能替代。新增推理最多452次（432单帧+20上下文），只在已有远端队列结束后运行。此时未报告准确率；保存模型原始回答后再逐阶段/实例/视频统计，区分不可判定、other和解析失败。答对不直接叫医学有效证据，答错不等于无信息；该诊断不能单独解释整视频漏检因果。\n\n## 保留项\n\n未完成的真实人工盲审和32B诊断明确待补；不为lambda=0或任何selector预写理由。Overleaf未修改，未push。\n'''
(R/'RESULTS_DRAFT.md').write_text(text)
dump(R/'provenance/artifact_hashes.json',{str(p.relative_to(R)):sha(p) for p in R.rglob('*') if p.is_file() and 'artifact_hashes' not in p.name})
dump(R/'CPU_COMPLETE.json',dict(videos=len(V),candidates=sum(a['n_candidates'] for a in audit),target_instances=54,single_frames=len(samples),context_calls=len(context),blind_events=len(keys),gpu_jobs_started=0))
print((R/'CPU_COMPLETE.json').read_text())
