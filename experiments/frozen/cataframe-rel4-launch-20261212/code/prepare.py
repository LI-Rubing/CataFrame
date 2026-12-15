import csv, hashlib, json, os, sys, time, concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
META=Path('@@CATAFRAME_CODE_ROOT@@/meta')
RAW=Path('@@CATAFRAME_DATA_ROOT@@')
MODEL=Path('@@CATAFRAME_MODEL_PATH@@')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def save(name,obj):
 with (ROOT/name).open('x') as f: json.dump(obj,f,indent=2)
if __name__=='__main__':
 splits=json.loads((META/'splits.json').read_text()); rows={int(r['video_id']):r for r in csv.DictReader((META/'videos.csv').open())}
 prev=json.loads(Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-baseline-20261212/sample_20_manifest.json').read_text()); exposed={int(v['video_id']) for v in prev['videos']}
 videos=[]
 for split in ['val','test']:
  for vid in splits[split]:
   r=rows[vid];p=RAW/r['video_file']; assert p.is_file(),p
   videos.append(dict(video_id=vid,video_file=r['video_file'],video_path=str(p),n_frames=int(r['n_frames']),fps=float(r['fps']),duration_sec=int(r['n_frames'])/float(r['fps']),surgeon=int(r['surgeon']),split=split,previous_test20_exposed=vid in exposed,file_size_bytes=p.stat().st_size))
 print('HASHING videos',len(videos),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
  for v,digest in zip(videos,pool.map(lambda v:sha(v['video_path']),videos)): v['sha256']=digest
 save('manifest.json',{'source_split_sha256':sha(META/'splits.json'),'source_videos_csv_sha256':sha(META/'videos.csv'),'videos':videos,'no_gt_access_for_selection_or_inference':True})
 for split in ['val','test']:save(split+'_manifest.json',{'split':split,'videos':[v for v in videos if v['split']==split]})
 methods=['uniform1fps','uniform0.5fps','uniform0.25fps','ktv_stage1','maxinfo_fast','qca_hf_blip','medr_reimpl','surg_adaptive','dafs_upstream','focus_blip_hf','blip_topk_hf']
 plan=dict(methods=methods,n_val=10,n_test=91,base_jobs=1111,test_base_jobs=1001,model_path=str(MODEL),historical_32b_revision=None,model_revision_note='Local pre-existing 32B snapshot; historic remote revision unavailable, current full file SHA256 frozen separately. Do not claim a verified upstream commit.',mapping={'1':[3],'2':[5],'3':[6,9],'4':[8]},non_target='No output segment; evaluated as background on full timeline, separate target-only metrics',dtype='bfloat16',frozen=True,max_frames=1024,max_pixels=50176,min_pixels=4096,max_new_tokens=4096,do_sample=False,temperature=None,top_p=None,top_k=None,attn_implementation='sdpa',selector_budget='even round(duration * .25), clamped2..1024',query_policy='Four rel4 descriptions, I/A combines original phase6 and9; no GT input',candidate_pool='Whole video ~1fps, max1024, uniform native frame indices, JPEG quality80; inference redecodes selected original indices',uniform_protocol='Uniform1/.5/.25 sample native full axis directly (historical protocol); matched-K controls sample common 1fps pool. Save exact indices; do not claim identical candidate protocol for DAFS native candidate pool.',dafs_protocol='Upstream native duration-based candidates (384 for all current videos), explicit separate candidate pool caveat',under_budget='No padding; retain selected unique count and actual even count consumed. If processor requires dropping last odd selection record it and enqueue matched actual-K uniform.',test_gate='All val jobs and dynamically added controls finish without execution failures; CPU interface audit passed; no performance-based tuning or test-driven changes',previous_test20_exposure=sorted(exposed),evaluation_intervals='[start,end), original inclusive GT ends converted +1 frame',adaptation_warnings={'ktv_stage1':'DINO-small CLS instead of official large pooler; no token pruning','maxinfo_fast':'Adapted tol .30/minK8/maxKbudget, not verified official defaults','qca_hf_blip':'HF BLIP adaptation; quotas differ from official implementation','medr_reimpl':'Approximate paper implementation: global SSIM, manual thresholds, endpoint affinity, no OCR. Not strict reproduction','focus_blip_hf':'HF BLIP scorer adaptation, not original LAVIS','surg_adaptive':'Existing custom training-free baseline, not a new claimed method'})
 save('FROZEN_PLAN.json',plan)
 for sub in ['queue_pending','queue_running','queue_done','queue_failed','results','logs','feature_cache','candidate_cache','selections']:(ROOT/sub).mkdir()
 for v in sorted(videos,key=lambda v:(v['split']!='val',-v['duration_sec'])):
  for mi,m in enumerate(methods):
   k=max(2,min(1024,int(round(v['duration_sec']*.25)),v['n_frames'])); k-=k%2
   jid=f"{v['split']}__{m}__vid{v['video_id']}"
   filename=f"{0 if v['split']=='val' else 1}_{mi:02d}_{int(200000-v['duration_sec']*100):06d}_{jid}.json"
   with (ROOT/'queue_pending'/filename).open('x') as f: json.dump(dict(job_id=jid,method=m,video_id=v['video_id'],target_k=k,split=v['split']),f)
 print('QUEUE READY val110 test1001; hashing model files',flush=True)
 files=sorted(p for p in MODEL.iterdir() if p.is_file())
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  hashes=list(pool.map(sha,files))
 save('model_files_sha256.json',{'path':str(MODEL),'revision':None,'files':[{'file':p.name,'bytes':p.stat().st_size,'sha256':h} for p,h in zip(files,hashes)]})
 save('code_sha256.json',{p.name:sha(p) for p in sorted((ROOT/'code').glob('*.py'))})
 print('FROZEN_READY',flush=True)
