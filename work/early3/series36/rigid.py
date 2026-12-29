# Exact ratio consensus. Uses no coordinates, labels, class grouping, ground-truth subset size or bijection hints.
import numpy as np,time
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from pathlib import Path
def fit(a,b,initial):
 n,m=len(a),len(b)
 A=np.log(a+np.eye(n));B=np.log(b+np.eye(m))
 i,j=np.triu_indices(n,1);u,v=np.triu_indices(m,1)
 # Random deterministic independent sparse sample of source edges. Exact distance ratios repeat when many vertices are intact.
 ix=np.random.default_rng(36541).permutation(len(i))[:24]
 values=(B[u,v][None,:]-A[i[ix],j[ix]][:,None]).ravel()
 hits,counts=np.unique((values*1.e9).round().astype(np.int64),return_counts=True)
 if counts.max()<max(4,int(len(ix)*.25)):return initial,np.zeros(n,bool)
 delta=hits[counts.argmax()]/1.e9
 # A compatible edge must connect two inliers. Vote by matching each log distance, up to tolerance. Require an injective maximum assignment.
 z=B[u,v].argsort();e=B[u[z],v[z]]
 x=A[i,j]+delta
 pos=np.clip(e.searchsorted(x),1,len(e)-1)
 pos=pos-((abs(e[pos]-x)>abs(e[pos-1]-x)).astype(int))
 ok=np.where(abs(e[pos]-x)<1.e-8)[0]
 t=z[pos[ok]]
 vot=np.zeros((n,m),int)
 for left in (i[ok],j[ok]):
  for right in (u[t],v[t]):np.add.at(vot,(left,right),1)
 r,p=linear_sum_assignment(-vot)
 core=vot[r,p]>=max(4,int(.4*n))
 if core.sum()<.6*n:return initial,np.zeros(n,bool)
 if not core.all():
  can=np.setdiff1d(np.arange(m),p[core])
  D=cdist(A[~core][:,core]+delta,B[can][:,p[core]])
  p[~core]=can[linear_sum_assignment(D)[1]]
 return p,core
def residual(a,b,p):
 i,j=np.triu_indices(len(a),1);x=a[i,j];y=b[p[i],p[j]]
 # Cost after a global scale fit, plus a mild robust saturation to limit isolated outliers.
 z=np.abs(x-y*(x@y)/(y@y))
 return np.mean(np.minimum(z**2,.015))
def solve(a,b,pool):
 p=pool[np.argmin([residual(a,b,p)for p in pool])]
 w,core=fit(a,b,p)
 return p,w,core
def main():
 import subscore
 fnames=[np.load(f'raw/subset_{r}.npz')for r in range(12)];stats=[]
 for j,(_,_,kind) in enumerate(fnames[0]['specs']):
  src=Path(f'raw/strong_{j}.npz');f=np.load(src)
  saved={k:f[k]for k in f.files if k not in ['portfolio','exactCore']}
  before=[];after=[];flags=[]
  for r,d in enumerate(fnames):
   pool=[p[r]for p in saved.values()]+[d[f'{j}_beam'],d[f'{j}_scaleTriangle']]
   x,y,inliers=solve(d[f'{j}_a'],d[f'{j}_b'],pool)
   before.append(x);after.append(y);flags.append(inliers)
   truth=d[f'{j}_truth']
   stats.append(dict(case=j,condition=kind,replica=r,n=len(y),claimed=inliers.sum(),right=int(((y==truth)&inliers).sum()),wrong=int(((y!=truth)&inliers).sum()),unavailable=int((truth<0).sum()),absentRejected=int(((truth<0)&~inliers).sum())))
  np.savez(f'raw/rigid_{j}.npz',inliers=flags,portfolio=before,exactCore=after)
  print(j,kind,np.sum(flags),flush=True)
 subscore.tab('C1_exactCore',stats)
 subscore.main()
if __name__=='__main__':main()

