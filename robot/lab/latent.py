"""Skill induction from per-round NSM proposals only. No simulator, raw actions, file names or language labels."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import eigh
from scipy.cluster.vq import kmeans2
from scipy.ndimage import median_filter
from pathlib import Path
M=Path('lab/memory')
def V(key,split='fit'):
 f=np.load(M/f'view_{key}_{split}.npz')
 return f['index'],f['resp'].reshape(len(f['index']),-1).astype(np.float64)
def basis(x,index):
 # Find stationary recurring latent states by maximum autocorrelation, using 3 window lags.
 mu=x.mean(0);Y=x-mu
 w,c=eigh(Y.T@Y/len(Y),subset_by_index=(Y.shape[1]-24,Y.shape[1]-1))
 c=c[:,::-1]/np.sqrt(w[::-1]+w[-1]*1.e-6)
 a=Y@c
 sv=[]
 for l in [1,2,3]:
  t=index[l:,0]==index[:-l,0];cross=a[:-l][t].T@a[l:][t]/t.sum()
  sv.append((cross+cross.T)/2)
 vals,R=eigh(np.mean(sv,axis=0))
 return mu,c@R[:,::-1],vals[::-1]
def groups(index):
 for i in np.unique(index[:,0]):yield np.flatnonzero(index[:,0]==i)
def fit_states(z,ix):
 c,_=kmeans2(z,2,minit='++',seed=382,iter=60)
 ids=np.array([s[0]for s in groups(ix)])
 if np.argmin(cdist(z[ids].mean(0,keepdims=True),c))==1:c=c[::-1].copy()
 return c
def graph(z,c,ix):
 ids=cdist(z,c).argmin(1);out=[]
 for i in groups(ix):
  bits=median_filter(ids[i],size=3,mode='nearest')
  out.append(bits)
 return out
def explore(key):
 ix,x=V(key);mu,Q,val=basis(x,ix);Z=(x-mu)@Q
 print(key,'slow',val[:7].round(3))
 for j in range(6):
  z=Z[:,j:j+1]
  c=fit_states(z,ix)
  a=graph(z,c,ix)
  print(j,'modes',c.ravel().round(2),'never',sum(not s.any()for s in a),'begin active',sum(s[0]for s in a),'mean',round(np.mean([s.mean()for s in a]),2),'switch hist',np.bincount([np.count_nonzero(np.diff(s)) for s in a]))
 print('first 8')
 for s in graph(Z[:,:1],fit_states(Z[:,:1],ix),ix)[:8]:print(''.join(str(v)for v in s))
if __name__=='__main__':
 for key in 'AB':explore(key)

