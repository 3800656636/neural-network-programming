"""Create isolated tensor instructions using only the inferred dictionaries."""
from thirty_solve import *
def prepare(s):
 book=dense(f'models/terms_{s}.npz')
 vm=dense(f'models/letters_{s}.npz')
 panel=dense(f'raw/resolve30_{s}.npz')
 x=dense(where/f'input_{s}.npz')['clips']
 n=len(book['key'])
 p=sensor(x.reshape(-1,2,12),vm).reshape(*x.shape[:3],72)
 d=dense(where/f'deploy_{s}.npz');g,t=d['guard'],d['rule'];L=len(g)
 rng=np.random.default_rng(s+1916273)
 F1=rng.random((L,n)).argsort(1);F2=rng.random((L,n*2)).argsort(1)
 addr,index=np.unique(panel['code'][panel['unique']==1],axis=0,return_inverse=True)
 cert=np.full(len(panel['code']),-1)
 cert[panel['unique']==1]=index.reshape(-1)
 W={}
 for row,name in enumerate(addr):
  # The text rule is defined on all 330 names; compile entries only when every referenced target is available.
  back=np.full(t.shape[-1],-1)
  back[name]=np.arange(n)
  targets=back[t[:,:,name]]
  if targets.min()<0:cert[cert==row]=-1;continue
  c=g[:,name].astype('f')
  order=np.arange(L)[:,None]
  k=book['key']
  one=k[F1]
  flag=(2*c[order,F1]-1)[:,:,None]
  two=np.concatenate([np.tile(k,(2,1)),np.repeat([-1.,1.],n).astype('f')[:,None]],1)[F2]
  dest=targets.reshape(L,2*n)[order,F2]
  payload=book['write'][dest]
  for i,z in enumerate([one,flag,two,payload]):W[f'M{row}_{i}']=z
  # Additional controls receive the keys and targets in a separate file.
  np.savez_compressed(f'models/extra30_{s}_{row}.npz',targets=targets,guard=c,center=book['center'],raw=book['raw'],delta=(x[:,:,:,1]-x[:,:,:,0]))
 print(s,len(addr),n,p.shape,len(W),flush=True)
 np.savez_compressed(f'raw/index30_{s}.npz',cert=cert)
 np.savez_compressed(f'models/pack30_{s}.npz',scale=book['scale'],p=p,**W,**{k:v for k,v in vm.items()if k.startswith(('gate','out'))})
if __name__=='__main__':
 for s in ([int(v)for v in sys.argv[1:]]or list(range(6201,6209))):prepare(s)
