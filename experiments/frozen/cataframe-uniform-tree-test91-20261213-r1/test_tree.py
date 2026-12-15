import numpy as np
from tree_selector import pool_patch,build_tree
# independent block-mean reference, including feature channels remaining separate
raw=np.arange(2*16*16*3,dtype=np.float32).reshape(2,16,16,3)+1
p=pool_patch(raw)
for i in range(4):
 for j in range(4):
  r=raw[:,i*4:i*4+4,j*4:j*4+4].mean(axis=(1,2));r/=np.linalg.norm(r,axis=-1,keepdims=True)
  np.testing.assert_allclose(p[:,i,j],r,atol=1e-6)
# duplicate near pairs should merge locally and preserve medoid membership
x=np.array([0.,.01,1.,1.01]);dist=(x[:,None]-x[None,:])**2
cuts,tr=build_tree(dist,{2,3})
assert [(n['start'],n['end']) for n in cuts[2]]==[(0,2),(2,4)]
assert all(n['start']<=n['rep']<n['end'] for n in tr)
print('PASS block pooling reference; adjacent tree and real medoids')
