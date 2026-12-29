from frozen_numpy import *
from law_blind import PT
from stats36 import *
def traces():
 a=[dense(f'raw/mblike/p_{j:02d}.npz')for j in range(64)]
 return np.stack([v['trace']for v in a],axis=1),list(a[0]['names'])
def accepted(h):return (h[...,4]>.99)&(h[...,5]>np.log(1000))
def build():
 data,names=traces()
 rows=[]
 for s in range(6101,6109):
  acc=accepted(data[s-6101])
  f=dense(f'models/dense_{s}.npz')
  _,g,t=dictionary(dense(f'data/soft_text_{s}.npz'))
  rng=np.random.default_rng(s+456678)
  j1=rng.random((256,8)).argsort(1);j2=rng.random((256,16)).argsort(1)
  store={};codes={}
  for k in range(64):
   for j in range(6):
    for m in range(2):
     for n in [16,32]:
      if not acc[k,j,m,n-1]:continue
      choice=int(data[s-6101,k,j,m,n-1,3])
      if choice not in codes:
       idx=len(codes);codes[choice]=idx
       for b,v in enumerate(compile_book(f,PT[choice],g,t)):
        a=v[np.arange(len(g))[:,None],j1 if b<2 else j2]
        x,inv=np.unique(a.reshape(-1,a.shape[-1]),axis=0,return_inverse=True)
        store[f'{idx}_{b}_v']=x;store[f'{idx}_{b}_r']=inv.reshape(a.shape[:2]).astype('u1')
      rows.append(dict(seed=s,panel=k,conf=names[j],active=m,n=n,permutation=choice,bank=codes[choice]))
  np.savez_compressed(f'models/mbmem_{s}.npz',scale=f['scale'],count=len(codes),**store)
  print(s,len(codes),flush=True)
 write('summary/mb_deploy.csv',rows)
if __name__=='__main__':build()
