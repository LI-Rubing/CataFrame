import pathlib,json,hashlib,ast,shutil
R=pathlib.Path(__file__).resolve().parent
assert (R/'CPU_COMPLETE.json').exists()
for d in ['jobs','results','logs','events']:(R/d).mkdir(exist_ok=True)
module=ast.parse(pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-chapter3-evidence-20261212-r1/vendor/run_whole_video_v2.py').read_text())
defs=next(ast.literal_eval(n.value) for n in module.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PHASE_DEFINITIONS' for t in n.targets))
prompt='Inspect only the supplied visual evidence from cataract surgery. Classify the visible operation using these definitions:\n'+'\n'.join(f'{i}: {name} — {desc}' for i,name,desc in defs)+'\nIf the visible operation is outside these four definitions, use "other". If the evidence is insufficient to distinguish an operation, use "undecidable". Do not infer unseen preceding or subsequent actions. Return only a JSON object with one key "label", whose value is 1, 2, 3, 4, "other", or "undecidable".'
(R/'manifests/neutral_prompt.txt').write_text(prompt)
samples=json.loads((R/'manifests/single_frame_samples.json').read_text());ctx=json.loads((R/'manifests/context20.json').read_text());jobs=[]
for s in samples:jobs.append(dict(id=s['id'],mode='single',image_paths=[s['image_path']]))
for s in ctx:jobs.append(dict(id=s['id'],mode='context',image_paths=s['image_paths']))
for j in jobs:
 j['prompt_sha256']=hashlib.sha256(prompt.encode()).hexdigest();j['image_file_sha256']=[hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in j['image_paths']]
 (R/'jobs'/f'{j["id"]}.json').write_text(json.dumps(j,indent=2))
assert len(samples)==len(set((x['video_id'],x['source_frame']) for x in samples))
assert len(ctx)==20
shutil.copy2('@@CATAFRAME_RUNS_ROOT@@/cataframe-chapter3-evidence-20261212-r1/manifests/model_files_sha256_verified.json',R/'provenance/model_files_sha256_verified.json')
freeze={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list((R/'jobs').glob('*.json'))+[R/'manifests/neutral_prompt.txt',R/'FROZEN_PROTOCOL.json',R/'manifests/single_frame_samples.json',R/'manifests/context20.json',R/'diagnostic_worker.py',R/'diagnostic_coordinator.py',R/'report_diagnostic.py',R/'prepare_diagnostic.py',R/'daemon.sh',R/'wait_launch_ready.py']}
(R/'events/DIAGNOSTIC_FROZEN.json').write_text(json.dumps(dict(n_single=len(samples),n_context=len(ctx),n_calls=len(jobs),hashes=freeze),indent=2))
print('FROZEN',len(samples),len(ctx),flush=True)
