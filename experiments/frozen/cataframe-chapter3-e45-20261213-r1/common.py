"""Shared frozen legacy prompt/parser/evaluator adapters; no model loads."""
import ast,json,math,re,pathlib
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=pathlib.Path(__file__).resolve().parent
LEGACY=pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-rel4-32b-20261212')
MODEL='@@CATAFRAME_MODEL_PATH@@'
PYTHON='@@CATAFRAME_PYTHON@@'
MAP={3:1,5:2,6:3,9:3,8:4}
def load_functions(path,constants=()):
 ns=dict(np=np,re=re,json=json,math=math,linear_sum_assignment=linear_sum_assignment)
 tree=ast.parse(pathlib.Path(path).read_text());nodes=[]
 for node in tree.body:
  if isinstance(node,ast.FunctionDef):nodes.append(node)
  elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in node.targets):nodes.append(node)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
 return ns
def legacy_modules():
 vendor=ROOT/'vendor'
 rwv=load_functions(vendor/'run_whole_video_v2.py',('PHASE_DEFINITIONS','PROMPT_VERSION'))
 ev=load_functions(vendor/'eval_val10_compare_source.py')
 matcher=load_functions(vendor/'evaluate_rel4.py')
 return rwv,ev,matcher
def dump(path,obj):
 path=pathlib.Path(path);path.parent.mkdir(exist_ok=True,parents=True)
 with path.open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))
def nested_positions(n,stride):
 assert n%2==0 and stride>0
 left=list(range(0,n//2,stride))
 return sorted(left+[n-1-i for i in left])
def processor_inputs(processor,frames,v,indices,prompt,do_resize=False):
 text=processor.apply_chat_template([{'role':'user','content':[{'type':'video','video':frames},{'type':'text','text':prompt}]}],tokenize=False,add_generation_prompt=True)
 metadata=dict(fps=v['fps'],total_num_frames=v['n_frames'],frames_indices=indices,duration=v['duration_sec'])
 kw=dict(text=[text],videos=[frames],video_metadata=[metadata],do_sample_frames=False,min_pixels=4096,max_pixels=50176,return_tensors='pt')
 if not do_resize:kw['do_resize']=False
 inputs=processor(**kw)
 ids=inputs['input_ids'][0].tolist();decoded=processor.tokenizer.decode(ids,skip_special_tokens=False)
 grid=inputs['video_grid_thw'].tolist();assert grid==[[len(indices)//2,12,16]],grid
 times=[i/v['fps'] for i in indices]
 expected=[round((times[i]+times[i+1])/2,1) for i in range(0,len(times),2)]
 actual=[float(t) for t in re.findall(r'<([0-9]+(?:\.[0-9]+)?) seconds>',decoded)]
 assert actual==expected,(actual[:3],expected[:3])
 video_token=processor.tokenizer.convert_tokens_to_ids('<|video_pad|>');count=ids.count(video_token)
 assert count==len(indices)//2*48
 assert len(indices)==len(set(indices)) and len(ids)+4096<=262144
 audit=dict(passed=True,frame_count=len(indices),unique_frames=len(set(indices)),video_grid_thw=grid,processor_resolution=[256,192],temporal_patch_size=2,video_token_count=count,input_token_count=len(ids),max_position_embeddings=262144,actual_timestamp_tokens_sec=actual,original_frame_timestamps_sec=times,temporal_pairs=[indices[i:i+2] for i in range(0,len(indices),2)],input_ids=ids,expanded_text=decoded,do_resize=do_resize)
 return inputs,audit
