import hashlib,json,pathlib,shutil,time
R=pathlib.Path(__file__).resolve().parent
V=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-videosum-20261213-r1')
P=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-prism-rajpal-20261213-r1')
for folder in ['audit','events','jobs','results','logs','selections','feature_cache','reports','evaluations']:(R/folder).mkdir(exist_ok=True)
for name in ['resnet18_DOWNLOAD_READY.json','clip_base32_DOWNLOAD_READY.json']:
 if not (R/'events'/name).exists():shutil.copy2(P/'events'/name,R/'events'/name)
checks=json.loads((V/'audit/UNIFORM_REUSE.json').read_text());assert checks['all_pass']
rows=[r for r in checks['rows'] if r['split']=='test'];assert len(rows)==91
for r in rows:
 src=pathlib.Path(r['source']);dst=R/'results'/src.parent.name/'attempt_01'
 if not dst.exists():shutil.copytree(src,dst)
(R/'audit/UNIFORM_REUSE.json').write_text(json.dumps(dict(all_pass=True,rows=rows),indent=2))
assert hashlib.sha256((R/'prism_selector.py').read_bytes()).hexdigest()==hashlib.sha256((P/'prism_selector.py').read_bytes()).hexdigest()
assert hashlib.sha256((R/'inference_worker.py').read_bytes()).hexdigest()==hashlib.sha256((P/'inference_worker.py').read_bytes()).hexdigest()
names=['prism_worker.py','prism_selector.py','common.py','inference_worker.py','evaluate.py','report.py','coordinator.py','METHOD_SPEC.md','prepare_test.py']
f=R/'events/FREEZE.json'
if not f.exists():f.write_text(json.dumps(dict(time=time.time(),scientific_protocol='unchanged from PRISM val10; only split parameterization and actual-split filtering',reference=str(P),val_report=str(P/'reports/val/REPORT.md'),new_test_jobs=91,uniform_reused=91,test_tuning=False,source_hashes={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in names}),indent=2))
print('TEST91_FROZEN_UNIFORM_REUSE91_PASS')
