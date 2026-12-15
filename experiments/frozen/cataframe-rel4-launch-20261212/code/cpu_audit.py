import json
from pathlib import Path
from transformers import AutoProcessor
import run_whole_video_v2 as rwv
from worker_rel4 import interface_audit,ROOT,Q32,save_new
manifest=json.loads((ROOT/'manifest.json').read_text())
v=min((v for v in manifest['videos'] if v['split']=='val'),key=lambda v:v['duration_sec'])
frames,info=rwv.sample_video_frames(v['video_path'],1.,1024,50176)
p=AutoProcessor.from_pretrained(Q32);prompt=rwv.build_prompt(info['duration_sec'])
text=p.apply_chat_template([{'role':'user','content':[{'type':'video','video':frames},{'type':'text','text':prompt}]}],tokenize=False,add_generation_prompt=True)
x=p(text=[text],videos=[frames],video_metadata=[dict(fps=info['native_fps'],total_num_frames=info['native_total_frames'],frames_indices=info['frame_indices'],duration=info['duration_sec'])],do_sample_frames=False,min_pixels=4096,max_pixels=50176,return_tensors='pt')
audit=interface_audit(p,x,info,text);audit['video_id']=v['video_id'];audit['full_prompt']=prompt;save_new(ROOT/'CPU_INTERFACE_AUDIT_PASSED.json',audit)
print('CPU_INTERFACE_PASSED',v['video_id'],audit['frame_count'],audit['video_grid_thw'],audit['input_token_count'],flush=True)
print('timestamps first/middle/last',*[audit['actual_timestamp_tokens_sec'][i] for i in [0,len(audit['actual_timestamp_tokens_sec'])//2,-1]],flush=True)
