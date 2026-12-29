import numpy as np,sys,csv,itertools,json,hashlib
from pathlib import Path
def write(f,rows):
 rows=list(rows)
 assert rows
 f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
 with open(f,'w',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
def read(f):
 with open(f,encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def twoway(x,r=3000,seed=820047):
 # crossed units in rows and columns, paired resampling, returns population mean and boot bounds
 x=np.asarray(x);n,m=x.shape[:2]
 rng=np.random.default_rng(seed)
 a=rng.multinomial(n,np.ones(n)/n,size=r)/n
 b=rng.multinomial(m,np.ones(m)/m,size=r)/m
 tmp=(a@x.reshape(n,-1)).reshape(r,m,-1)
 boot=np.einsum('nm,nmk->nk',b,tmp)
 return np.vstack([x.reshape(n*m,-1).mean(0),np.percentile(boot,[2.5,97.5],axis=0)]).reshape((3,)+x.shape[2:])
def interval(v,k):
 return {k+l:x for l,x in zip(['','_lo','_hi'],v)}
def boot_w(n,r=3000,s=930087):
 return np.random.default_rng(s).multinomial(n,np.ones(n)/n,size=r)
def bootmat(x,w):
 x=np.asarray(x)
 return np.vstack([x.mean(0),np.percentile((w/w.sum(1,keepdims=True))@x,[2.5,97.5],axis=0)])
