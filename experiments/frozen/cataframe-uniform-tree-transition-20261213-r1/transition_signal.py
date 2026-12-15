"""Visual features only. No annotations, predictions, or GT dependencies."""
import numpy as np
from tree_selector import norm

def change_signal(patch,window=3,align=False):
 p=patch.reshape(len(patch),4,4,-1);n=len(p);score=np.zeros(n);cross=np.zeros(n);within=np.zeros(n);shift=np.zeros(n);region_count=np.zeros(n)
 for t in range(window,n-window+1):
  a=p[t-window:t].reshape(window,16,-1);b=p[t:t+window].reshape(window,16,-1)
  # A region must differ across windows consistently, while each side is internally stable.
  ab=np.clip((1-np.einsum('ird,jrd->ijr',a,b))/2,0,1)
  aa=np.clip((1-np.einsum('ird,jrd->ijr',a,a))/2,0,1);bb=np.clip((1-np.einsum('ird,jrd->ijr',b,b))/2,0,1)
  intra=np.maximum(aa.mean((0,1)),bb.mean((0,1)));inter=np.quantile(ab,.25,axis=(0,1));delta=np.maximum(inter-2*intra,0)
  # Require two or more persistent regions; top quartile retains small local operations.
  active=delta>1e-4;region_count[t]=active.sum();s=float(np.mean(np.sort(delta)[-4:])) if active.sum()>=2 else 0.
  x=norm(a.mean(0)).reshape(4,4,-1);y=norm(b.mean(0)).reshape(4,4,-1);base=float(np.mean(np.sum(x*y,axis=-1)));best=base;bestshift=(0,0)
  for dy in [-1,0,1]:
   for dx in [-1,0,1]:
    if dx==dy==0:continue
    ya=slice(max(0,dy),min(4,4+dy));yb=slice(max(0,-dy),min(4,4-dy));xa=slice(max(0,dx),min(4,4+dx));xb=slice(max(0,-dx),min(4,4-dx))
    val=float(np.mean(np.sum(x[ya,xa]*y[yb,xb],axis=-1)))
    if val>best:best=val;bestshift=(dy,dx)
  shift[t]=max(0,best-base)
  if align and shift[t]>.02:
   dy,dx=bestshift;ya=slice(max(0,dy),min(4,4+dy));yb=slice(max(0,-dy),min(4,4-dy));xa=slice(max(0,dx),min(4,4+dx));xb=slice(max(0,-dx),min(4,4-dx))
   ar=p[t-window:t,ya,xa].reshape(window,-1,p.shape[-1]);br=p[t:t+window,yb,xb].reshape(window,-1,p.shape[-1])
   ab2=np.clip((1-np.einsum('ird,jrd->ijr',ar,br))/2,0,1)
   aa2=np.clip((1-np.einsum('ird,jrd->ijr',ar,ar))/2,0,1);bb2=np.clip((1-np.einsum('ird,jrd->ijr',br,br))/2,0,1)
   dd=np.maximum(np.quantile(ab2,.25,axis=(0,1))-2*np.maximum(aa2.mean((0,1)),bb2.mean((0,1))),0)
   s=min(s,float(np.mean(np.sort(dd)[-max(1,int(np.ceil(len(dd)/4))):]))) if (dd>1e-4).sum()>=2 else 0.
  score[t]=s;cross[t]=float(inter.mean());within[t]=float(intra.mean())
 return dict(raw=score,cross=cross,within=within,translation_gain=shift,active_regions=region_count)
