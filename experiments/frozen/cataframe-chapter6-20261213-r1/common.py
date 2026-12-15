from __future__ import annotations
import ast, json, math, pathlib, re, time
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = pathlib.Path(__file__).resolve().parent
MODEL = '@@CATAFRAME_MODEL_PATH@@'
PYTHON = '@@CATAFRAME_PYTHON@@'
DINO_NAME = 'facebook/dinov2-small'
DINO_PATH = '@@CATAFRAME_DINO_PATH@@'
DINO_REV = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
BLIP2_PATH = '@@CATAFRAME_BLIP2_PATH@@'
VAL_DIR = pathlib.Path('@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212')
VAL_POOL = VAL_DIR / 'exported_1fps_jpegs'
DATA_ROOT = pathlib.Path('@@CATAFRAME_DATA_ROOT@@')
MAP = {3:1, 5:2, 6:3, 9:3, 8:4}


def atomic_json(path: pathlib.Path, obj, *, exclusive: bool = True):
    path = pathlib.Path(path); path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + f'.tmp.{time.time_ns()}')
    with tmp.open('w') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x,'tolist') else str(x))
        f.write('\n')
    if exclusive:
        with path.open('x') as f:
            f.write(tmp.read_text())
        tmp.unlink()
    else:
        tmp.replace(path)


def load_functions(path, constants=()):
    ns = dict(np=np, re=re, json=json, math=math, linear_sum_assignment=linear_sum_assignment)
    tree = ast.parse(pathlib.Path(path).read_text()); nodes=[]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef): nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets): nodes.append(node)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return ns


def legacy_modules():
    vendor=ROOT/'vendor'
    rwv=load_functions(vendor/'run_whole_video_v2.py',('PHASE_DEFINITIONS','PROMPT_VERSION'))
    ev=load_functions(vendor/'eval_val10_compare_source.py')
    matcher=load_functions(vendor/'evaluate_rel4.py')
    return rwv,ev,matcher


def manifest(split: str):
    path=ROOT/'manifests'/('val10_manifest.json' if split=='val' else 'test91_manifest.json')
    d=json.loads(path.read_text()); return d,{int(v['video_id']):v for v in d['videos']}


def target_k(duration_sec: float):
    k=max(2,min(1024,int(round(float(duration_sec)*0.25))))
    if k%2: k=max(2,k-1)
    return k


def load_pool(vid: int, v: dict):
    if v.get('split')=='val' or int(vid) in {288,295,350,810,846,847,856,883,896,921}:
        d=VAL_POOL/f'vid_{vid}'
        if (d/'meta.json').exists():
            meta=json.loads((d/'meta.json').read_text())
            from PIL import Image
            frames=[np.asarray(Image.open(d/f'{i:04d}.jpg').convert('RGB')) for i in range(meta['actual_num_frames'])]
            return frames,meta
    import cv2
    cap=cv2.VideoCapture(v['video_path']); assert cap.isOpened(),v['video_path']
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS)); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); dur=n/fps
        count=max(2,min(int(round(dur)),1024,n))
        if count%2: count=max(2,count-1)
        idx=sorted(set(int(round(x)) for x in np.linspace(0,n-1,num=count)))
        if len(idx)%2 and len(idx)>2: idx=idx[:-1]
        wanted=set(idx); out={}; i=0
        while i<=idx[-1]:
            if i in wanted:
                ok,frame=cap.read(); assert ok,(vid,i)
                out[i]=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            else:
                if not cap.grab(): break
            i+=1
        idx=[i for i in idx if i in out]
        if len(idx)%2 and len(idx)>2: idx=idx[:-1]
        meta={
            'native_fps':fps,'native_total_frames':n,'native_resolution':[w,h],'duration_sec':dur,
            'target_fps':1.0,'max_frames':1024,'max_pixels_per_frame':50176,
            'actual_num_frames':len(idx),'effective_fps':len(idx)/dur,
            'resized_resolution':[int(out[idx[0]].shape[1]),int(out[idx[0]].shape[0])],
            'resized_pixels_per_frame':int(out[idx[0]].shape[0]*out[idx[0]].shape[1]),
            'frame_indices':idx,'frame_timestamps_sec':[i/fps for i in idx],'video_id':vid,'video_file':v['video_file']
        }
        return [out[i].copy() for i in idx],meta
    finally: cap.release()


def processor_inputs(processor, frames, v, indices, prompt):
    text=processor.apply_chat_template([{'role':'user','content':[{'type':'video','video':frames},{'type':'text','text':prompt}]}],tokenize=False,add_generation_prompt=True)
    metadata=dict(fps=v['fps'],total_num_frames=v['n_frames'],frames_indices=indices,duration=v['duration_sec'])
    inp=processor(text=[text],videos=[frames],video_metadata=[metadata],do_sample_frames=False,do_resize=False,min_pixels=4096,max_pixels=50176,return_tensors='pt')
    ids=inp['input_ids'][0].tolist(); decoded=processor.tokenizer.decode(ids,skip_special_tokens=False)
    grid=inp['video_grid_thw'].tolist(); assert grid==[[len(indices)//2,12,16]],grid
    times=[i/v['fps'] for i in indices]
    expected=[round((times[i]+times[i+1])/2,1) for i in range(0,len(times),2)]
    actual=[float(t) for t in re.findall(r'<([0-9]+(?:\.[0-9]+)?) seconds>',decoded)]
    assert actual==expected,(actual[:3],expected[:3])
    token=processor.tokenizer.convert_tokens_to_ids('<|video_pad|>'); count=ids.count(token)
    assert count==len(indices)//2*48
    assert len(indices)==len(set(indices)) and len(ids)+4096<=262144
    return inp,dict(passed=True,frame_count=len(indices),unique_frames=len(set(indices)),video_grid_thw=grid,processor_resolution=[256,192],video_token_count=count,input_token_count=len(ids),actual_timestamp_tokens_sec=actual,original_frame_timestamps_sec=times,temporal_pairs=[indices[i:i+2] for i in range(0,len(indices),2)],do_resize=False)
