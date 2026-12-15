"""Execute released VideoSum feature-descriptor and clustering source blocks."""
import ast,functools,time,types,textwrap
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
UP=ROOT/'official_v008/src'
CONFIG=dict(upstream='1fc094f694321b38caa15e8792e6fa41f387196a',version='videosum_v008_commonpool_r1',time_smoothing=0.,random_state=0,methods=['inception','uid','scda'])

def functions(path,names,ns):
    tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)

@functools.lru_cache(None)
def namespace():
    import numba,faiss,sklearn_extra.cluster,skimage.measure,scipy.ndimage
    ns=dict(np=np,numba=numba,faiss=faiss,sklearn_extra=sklearn_extra,skimage=skimage,scipy=scipy,time=time)
    functions(UP/'uid.py',{'numba_uid'},ns)
    tree=ast.parse((UP/'videosum.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='VideoSummariser')
    f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='frame_distance_matrix');f.decorator_list=[]
    exec(compile(ast.Module(body=[f],type_ignores=[]),'official_frame_distance_matrix','exec'),ns)
    ns['videosum']=types.SimpleNamespace(numba_uid=ns['numba_uid'],VideoSummariser=types.SimpleNamespace(frame_distance_matrix=ns['frame_distance_matrix']))
    scda=ast.parse((UP/'_methods/scda.py').read_text());outer=next(n for n in scda.body if isinstance(n,ast.FunctionDef))
    inner=next(n for n in outer.body if isinstance(n,ast.FunctionDef) and n.name=='numba_cosine_dist')
    exec(compile(ast.Module(body=[inner],type_ignores=[]),'official_scda_cosine','exec'),ns)
    return ns

@functools.lru_cache(None)
def descriptor_code():
    s=(UP/'_methods/scda.py').read_text();s=s[s.index('        # Sum tensor over channels'):s.index('        # Add feature vector to our list')]
    return compile('\n'.join(l[8:] if l.startswith('        ') else l for l in s.splitlines()),'official_scda_descriptor','exec')

def scda_descriptor(tensor):
    ns=namespace().copy();ns['tensor']=tensor
    exec(descriptor_code(),ns)
    return ns['scda']

@functools.lru_cache(None)
def cluster_code(method):
    lines=(UP/'_methods'/f'{method}.py').read_text().splitlines()
    marker='if len(latent_vectors) < self.number_of_frames:' if method=='inception' else '# Compute distance matrix' if method=='uid' else '# Compute cosine distances'
    begin=next(i for i,l in enumerate(lines) if l.strip()==marker)
    end=next(i for i,l in enumerate(lines) if i>begin and l.strip()=='# Retrieve the video frames corresponding to the cluster means')
    return compile(textwrap.dedent('\n'.join(lines[begin:end])),'official_'+method+'_cluster','exec')

def select(method,vectors,k):
    obj=types.SimpleNamespace(number_of_frames=k);ns=namespace().copy()
    ns.update(self=obj,latent_vectors=vectors,time_smoothing=0.,eps=1e-6)
    started=time.perf_counter();exec(cluster_code(method),ns)
    positions=sorted(map(int,obj.indices_));assert len(positions)==len(set(positions))==k
    assert positions[0]>=0 and positions[-1]<len(vectors)
    km=ns.get('kmedoids')
    return positions,dict(method=method,cluster_labels=np.asarray(obj.labels_).tolist(),medoid_positions=positions,sec=time.perf_counter()-started,n_iter=int(km.n_iter_) if km else 0,inertia=float(km.inertia_) if km else 0.,distance=ns.get('dist'),algorithm='pam' if method!='scda' else 'alternate')
