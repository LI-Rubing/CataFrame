import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import pathlib,json,hashlib
import numpy as np
from PIL import Image
from transformers import AutoProcessor
R=pathlib.Path(__file__).resolve().parent
MODEL='@@CATAFRAME_MODEL_PATH@@'
proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
prompt=(R/'manifests/neutral_prompt.txt').read_text();ctx=json.loads((R/'manifests/context20.json').read_text());records=[]
for s in ctx:
 imgs=[Image.open(x).convert('RGB') for x in s['image_paths']]
 tensors=[]
 for ims in [[imgs[1]],imgs]:
  messages=[dict(role='user',content=[dict(type='image') for _ in ims]+[dict(type='text',text=prompt)])]
  text=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
  inp=proc(text=[text],images=ims,do_resize=False,return_tensors='pt');grid=inp['image_grid_thw'].tolist()
  assert grid==[[1,12,16]]*len(ims),grid
  assert all(x not in text for x in ['start_sec','time_sec','timestamp','video_id','source_frame'])
  pix=inp['pixel_values'].numpy();tensors.append(pix)
  records.append(dict(center_id=s['center_id'],n_images=len(ims),grid=grid,tokens=inp['input_ids'].shape[-1],pixel_tensor_shape=list(pix.shape),pixel_tensor_sha256=hashlib.sha256(pix.tobytes()).hexdigest()))
 assert np.array_equal(tensors[0],tensors[1][192:384]),s['id']
 # Ensure identical center bytes to the frozen single-frame job.
 single=json.loads((R/'jobs'/f'{s["center_id"]}.json').read_text());assert single['image_file_sha256'][0]==hashlib.sha256(pathlib.Path(s['image_paths'][1]).read_bytes()).hexdigest()
(R/'events/PROCESSOR_CPU_GATE.json').write_text(json.dumps(dict(passed=True,pairs_checked=20,center_pixels_identical=True,no_timestamp_tokens=True,model_weights_loaded=False,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],records=records),indent=2))
print('PROCESSOR_GATE_PASSED: 20 exact-center pairs, grids [1,12,16], no GPU/model load',flush=True)
