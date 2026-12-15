"""Exercise the actual upstream clustering and compare distance definitions."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'deps'),str(ROOT)]
import numpy as np
from videosum_adapter import namespace,select,scda_descriptor
ns=namespace();rng=np.random.default_rng(20261213)
x=rng.uniform(.01,2,size=(32,24)).astype(np.float32)
ns['faiss'].omp_set_num_threads(2)
observed=ns['faiss'].pairwise_distances(x,x,ns['faiss'].METRIC_L2)
expected=((x[:,None,:]-x[None,:,:])**2).sum(axis=-1)
# FAISS norm/dot expansion and direct float32 subtraction differ by rounding.
np.testing.assert_allclose(np.clip(observed,0,None),expected,rtol=2e-6,atol=3e-5)
u=ns['videosum'].numba_uid(x)
mu=x.mean(axis=1);sd=x.std(axis=1)
np.testing.assert_allclose(u,np.sqrt((mu[:,None]-mu[None,:])**2+(sd[:,None]-sd[None,:])**2),rtol=1e-5,atol=5e-7)
tensor=rng.uniform(.01,2,size=(2048,8,8)).astype(np.float32);d=scda_descriptor(tensor);assert d.shape==(4096,) and np.isfinite(d).all()
rows=[]
for method in ['inception','uid','scda']:
 a,info=select(method,x,8);b,other=select(method,x,8)
 assert a==b and len(set(a))==8
 rows.append(dict(method=method,positions=a,n_iter=info['n_iter'],algorithm=info['algorithm']))
print(json.dumps(dict(passed=True,distance_definitions_verified=True,scda_dimension=len(d),deterministic_unique_k=rows),indent=2))
