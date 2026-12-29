# Strong system-identification baseline. Regress per-code sensor increments, no access to decoder during fitting or rollout.
from pathlib import Path
import os,itertools,numpy as np,sys,time
from scipy.linalg import solve
from collections import defaultdict
import csv
def save(file,rows):
 with open('summary/'+file+'.csv','w',encoding='utf-8-sig',newline='')as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def export():
 import scale as G
 for s in G.SEEDS:
  x,a,_,t=G.training(130200+s)
  G.atomicnp(f'data/Gpoly_{s}.npz',x=x,a=a,t=t)
 for j in (0,1):
  for held in range(2):
   x,a,_,t=G.truth(4096,(6138100 if not j else 6205130)+held*100,32,bool(held))
   G.atomicnp(f'data/GpolyRef_{j}_{held}.npz',x=x,a=a,t=t,Q=G.Q)
def mon(x,d):
 u=[np.ones((len(x),1))];q=u[0]
 for k in range(d):
  # one column for every monomial with non-decreasing coordinate index
  if k==0:ind=np.zeros(x.shape[1],dtype=int);idx=np.arange(x.shape[1])
  else:
   z=np.nonzero(idx[:,None]<=np.arange(x.shape[1]))
   ind,idx=z
  q=x[:,idx]*q[:,ind];u.append(q)
 return np.concatenate(u,axis=1)
def fit(x,a,t,d):
 b=[]
 for j in range(12):
  p=a==j;Z=mon(x[p],d);Y=t[p]-x[p]
  C=Z.T@Z
  penalty=1.e-6
  beta=solve(C+np.eye(len(C))*penalty,Z.T@Y,assume_a='pos',check_finite=False)
  b.append(beta)
 return np.array(b)
def run():
 rows=[]
 for s in range(3601,3604):
  z=np.load(f'data/Gpoly_{s}.npz');x,a,t=z['x'].astype(float),z['a'],z['t'].astype(float)
  for n in [131072]:
   for d in [1,2,3,4]:
    start=time.time();W=fit(x[:n],a[:n],t[:n],d)
    sec=time.time()-start
    results={'coef':W}
    for rep in [0,1]:
     for held in [0,1]:
      test=np.load(f'data/GpolyRef_{rep}_{held}.npz')
      h=test['x'].astype(float);H=[];ops=test['a']
      start=time.time()
      for op in ops:
       for j in range(12):
        m=op==j;h[m]+=mon(h[m],d)@W[j]
       H.append(h.copy())
      duration=time.time()-start
      e=(np.array(H)@test['Q'].T).reshape(32,-1,4,2)-test['t']
      err=np.linalg.norm(e,axis=3)
      side=np.where((ops//3)[:,:,None]!=np.arange(4),err,0).max(2)
      mx=err.max(2);results[f'e_{rep}_{held}']=mx;results[f'side_{rep}_{held}']=side
      for L in [1,4,8,16,32]:
       v=mx[:L].max(0)
       rows.append(dict(seed=s,degree=d,coefficients=W.size,tag=['primary','sensitivity'][rep],held=held,n=n,steps=L,success=(v<=.10).mean(),strict=(v<=.025).mean(),side=(side[:L].max(0)<=.10).mean(),med=np.nanmedian(v),fitSec=sec,inferSec=duration))
    print(s,d,W.size,round(sec,3),round(time.time()-start,2),rows[-1]['success'],flush=True)
    np.savez_compressed(f'raw/Gpoly_{n}_{s}_{d}.npz',**results)
 save('Gpoly_seed',rows)
 ag=defaultdict(list)
 for r in rows:ag[tuple(r[k]for k in list(r)[1:7])].append(r)
 rr=[{k:np.mean([u[k] for u in v]) if k in list(rows[0])[7:] else v[0][k] for k in list(rows[0])[1:]}for v in ag.values()]
 save('Gpoly',rr)
if __name__=='__main__':
 if 'export'in sys.argv:export()
 if 'run'in sys.argv:run()

