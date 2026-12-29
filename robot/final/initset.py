from registry import *
import torch,numpy as np,collections
def safe(p):
 with torch.serialization.safe_globals([(np._core.multiarray._reconstruct,"numpy.core.multiarray._reconstruct"),np.dtype,np.ndarray,type(np.dtype(np.float64)),type(np.dtype(np.float32)),(np._core.multiarray.scalar,"numpy.core.multiarray.scalar")]):
  a=torch.load(p,weights_only=True,map_location='cpu')
 a=np.asarray(a)
 if a.ndim==1:a=a.reshape(1,-1)
 assert a.ndim==2 and np.isfinite(a).all()
 return a
def write():
 A={}
 (D/'init').mkdir(exist_ok=True)
 for t in ['pot','fry','k4','cup','stove','bowl','close','pan']:
  b=task(native,t)
  f=native/'init_files'/b.parent.name/(b.stem+'.pruned_init')
  a=safe(f);A[t]=a;np.save(D/'init'/(t+'.npy'),a)
  print(t,a.shape,len(np.unique(a,axis=0)))
 for r in read(P/'plus.json'):
  p=Path(r['source'])
  if str(p) not in A:
   A[str(p)]=safe(p)
  dest='p'+(str(r['id'])if r['group'] in ('add','layout')else r['task'])
  np.save(D/'init'/(dest+'.npy'),A[str(p)])
 for k in ['pot','k4']:
  print('official initial same',k,np.array_equal(A[k],np.load(D/'init'/('p'+k+'.npy'))))
 print('all files',collections.Counter(x.shape for x in A.values()))
 for k in ['pot','fry']:
  for s in ['cup','stove','pan']:
   print('intersection',k,s,len(set(x.tobytes()for x in A[k])&set(x.tobytes()for x in A[s])))
if __name__=='__main__':write()
