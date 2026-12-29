from stats36 import *
from frozen_numpy import *
def build():
 rows=[]
 for s in range(6101,6109):
  d=dense(f'models/dense_{s}.npz')
  names,g,t=dictionary(dense(f'data/soft_text_{s}.npz'))
  a=dense(f'raw/lawblind_{s}.npz')
  r=np.random.default_rng(s+87591866)
  j1=r.random((256,8)).argsort(1);j2=r.random((256,16)).argsort(1)
  store={};codes={}
  for i,(m,k,n,mode,count,addr)in enumerate(zip(*(a[j]for j in ['panel','k','n','mode','surviving','addr']))):
   if k!=2 or mode not in ('random','active')or n not in (8,16,32):continue
   if count==0:
    rows.append(dict(seed=s,entry=i,mode=mode,n=n,panel=m,bank=-1));continue
   key=tuple(addr)
   if key not in codes:
    j=len(codes);codes[key]=j
    for b,mat in enumerate(compile_book(d,addr,g,t)):
     p=mat[np.arange(len(g))[:,None],j1 if b<2 else j2]
     x,inv=np.unique(p.reshape(-1,p.shape[-1]),axis=0,return_inverse=True)
     store[f'{j}_{b}_v']=x
     store[f'{j}_{b}_r']=inv.reshape(p.shape[:2]).astype(np.uint8)
   rows.append(dict(seed=s,entry=i,mode=mode,n=n,panel=m,bank=codes[key]))
  np.savez_compressed(f'models/lawmem_{s}.npz',scale=d['scale'],count=len(codes),**store)
  print(s,len(codes),flush=True)
 write('summary/law_deploy.csv',rows)
if __name__=='__main__':build()
