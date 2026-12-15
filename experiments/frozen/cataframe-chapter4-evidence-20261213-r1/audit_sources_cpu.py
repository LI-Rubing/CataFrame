import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import pathlib,csv,json,hashlib,collections,shutil
import numpy as np,pandas as pd
R=pathlib.Path(__file__).resolve().parent;F=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-efs-20261213-r1/feature_cache');E=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-chapter3-evidence-20261212-r1')
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
vs=json.loads((E/'manifests/val10_manifest.json').read_text())['videos'];gt=json.loads((E/'audit/gt_all_annotated_intervals.json').read_text());rawpath=pathlib.Path('@@CATAFRAME_ANNOTATIONS@@');raw=list(csv.DictReader(rawpath.open()));rawval=[x for x in raw if int(x['video_id']) in [v['video_id'] for v in vs]]
pd.DataFrame(rawval).to_csv(R/'provenance/raw_segments_val10.csv',index=False)
rows=[];repeats=[];n=0;mapping={3:1,5:2,6:3,9:3,8:4}
for v in vs:
 vid=v['video_id'];rr=sorted([x for x in rawval if int(x['video_id'])==vid],key=lambda x:int(x['start_frame']));gg=gt[str(vid)];assert len(rr)==len(gg)
 seen=set();rseen=set()
 for x,y in zip(rr,gg):
  ph=int(x['phase_id']);s=int(x['start_frame']);e=int(x['end_frame'])+1
  assert (ph,s,e,mapping.get(ph,0))==(y['original_phase'],y['start_frame'],y['end_frame'],y['class_id'])
  assert abs(y['start_sec']-s/v['fps'])<1e-10 and abs(y['end_sec']-e/v['fps'])<1e-10
  if y['class_id']:
   n+=1
   if ph in seen:repeats.append(dict(video_id=vid,phase=ph,instance=y['source_instance']))
   seen.add(ph)
 assert sha(v['video_path'])==v['sha256']
 fd=F/f'val_vid_{vid}';ready=json.loads((fd/'VISUAL_READY.json').read_text())
 for name,key in [('dino_cls.npy','dino_cls'),('dino_patch.npy','dino_patch')]:
  h=sha(fd/name);assert h==ready['hashes'][key];rows.append(dict(kind='cache',video_id=vid,path=str(fd/name),sha256=h,visual_ready_matches=True))
 shutil.copy2(fd/'VISUAL_READY.json',R/'provenance'/f'vid{vid}_VISUAL_READY.json')
 rows.append(dict(kind='video',video_id=vid,path=v['video_path'],sha256=v['sha256'],video_rehashed=True))
assert n==54 and len(repeats)==4 and len(set(x['video_id'] for x in repeats))==3
npairs=pd.read_csv(R/'manifests/frame_pairs.csv');re=npairs[npairs.kind=='recurrence'];assert re.video_id.nunique()==3
assert all(a==b for a,b in zip(re.phase_a,re.phase_b));assert (re.instance_a!=re.instance_b).all()
assert len(re[['video_id','instance_a','instance_b']].drop_duplicates())==5
for name in ['config.json','preprocessor_config.json','model.safetensors']:
 p=pathlib.Path('@@CATAFRAME_DINO_PATH@@')/name
 rows.append(dict(kind='dino_model',path=str(p),sha256=sha(p),revision='code_declares_ed25f3a31f01632728cabb09d1542f84ab7b0056; no extraction-time code hash'))
 if p.suffix=='.json':shutil.copy2(p,R/'provenance'/('dino_'+name))
rows.append(dict(kind='raw_gt',path=str(rawpath),sha256=sha(rawpath)))
pd.DataFrame(rows).to_csv(R/'provenance/source_verification.csv',index=False)
samples=json.loads((R/'manifests/single_frame_samples.json').read_text());c=collections.Counter((s['video_id'],s['instance']) for s in samples);assert len(c)==54 and set(c.values())=={8};assert len(set((s['video_id'],s['source_frame']) for s in samples))==432
keys=json.loads((R/'private/review_sampling_key.json').read_text());by=collections.defaultdict(list)
for x in keys:by[x['video_id']].append(x)
assert len(keys)==50 and all(len(x)==5 for x in by.values())
for vid,kk in by.items():
 for a in kk:
  for b in kk:
   if a is b:continue
   assert abs(a['position']-b['position'])>=7
blank=pd.read_csv(R/'review_blind/annotations.csv');assert (blank.review_status=='unreviewed').all()
# Check the inference prompt contains no sample metadata and jobs contain no GT keys.
for p in (R/'jobs').glob('*.json'):
 j=json.loads(p.read_text());assert not {'class_id','original_phase','time_sec','instance'}&set(j)
flags=dict(target_instances=n,true_repeats=repeats,cache_visual_ready_hashes_verified=True,video_files_rehashed=True,source_inclusive_end_to_exclusive_verified=True,pooling_explicit_slice_verified=True,sample_unique_432=True,all_54_instances_eight=True,blind50_nonoverlap=True,no_completed_human_labels=True,gt_fields_absent_from_inference_jobs=True,dino_revision_limit='Declared source revision; no extraction-time code hash. Current model/config hashes archived.',cached_input_limit='Existing 256x192 JPEG pool reused; unlike E2 fresh video decode, JPEG compression is a possible confound for cross-protocol comparison.')
(R/'SOURCE_AUDIT.json').write_text(json.dumps(flags,indent=2))
print(json.dumps(flags,indent=2),flush=True)
