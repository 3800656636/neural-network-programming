"""Selection and acoustic reader update. Neither step can access a digit annotation."""
from external_graph import *
from scipy.linalg import cho_factor,cho_solve
def kernel(x,z):return np.exp(6*(x@z.T-1))
def base(fold,kind):
 f=source(fold+1,kind)
 y=np.load(f'raw/voicePseudo_{fold}.npz')['exact4_0']
 X=f.reshape(len(y),-1).astype(float)
 mean=X.mean(0)
 X=unit(X-mean)
 C=cho_factor(kernel(X,X)+.05*np.eye(len(X)))
 W=cho_solve(C,np.eye(10)[y])
 def transform(x):return unit(x.reshape(-1,X.shape[1]).astype(float)-mean)
 def guide(z):
  q=transform(z);return kernel(q,X)@W
 def predict(z):
  q=transform(z);K=kernel(q,X)
  H=kernel(q,q[:300])-K@cho_solve(C,K[:300].T)
  return K@W,H
 return predict,guide

def active_order(s,H):
 v=dense(R/f'partition_{s}_self.npz')
 idx=v['centroid'][np.argsort(-v['n'])]
 res=H[:300].copy()
 order=[]
 for j in range(80):
  uncertainty=np.diag(res).copy()
  uncertainty[order]=-np.inf
  i=idx[j]if j<10 else uncertainty.argmax()
  assert i not in order
  order.append(i)
  res-=np.outer(res[:,i],res[i])/(res[i,i]+.05)
 return np.array(order)
def select():
 tic=time.time()
 for kind in modes:
  for group in range(6):
   learn,_=base(group,kind)
   for s in range(group+1,61,6):
    dest=R/f'update_{s}_{kind}.npz'
    if dest.exists():continue
    initial,H=learn(item(s,kind))
    if kind=='self':np.savez_compressed(R/f'selected_{s}.npz',natural=np.arange(80),active=active_order(s,H))
    np.savez(dest,base=initial,H=H)
   print(kind,group,round(time.time()-tic,2),flush=True)
def refresh(Z,H,y,asked):
 ids=np.asarray(asked);n=len(ids)
 residual=np.eye(10)[y[:n]]-Z[ids]
 return Z[300:]+H[300:,ids]@np.linalg.solve(H[ids][:,ids]+.05*np.eye(n),residual)

def infer():
 tic=time.time()
 for group in range(6):
  teachers={k:base(group,k)[1]for k in modes}
  d=dense('data/voicePrograms.npz')
  old=np.load(f'raw/voicePseudo_{group}.npz')['exact4_0']
  for s in range(group+1,61,6):
   a=dense(F/f'answers_{s}.npz')
   choose=dense(R/f'selected_{s}.npz')
   candidates={}
   for mode in ('natural','active'):
    prior=a[mode+'_A']
    effect=d['operator'][d['trigger'][old[prior]]]
    for obj in modes:
     z=teachers[obj](a[mode+'_'+obj]).reshape(2,80,10)
     scores=np.take_along_axis(z,effect,axis=-1)
     candidates[mode+'_'+obj]=scores.mean(0).argmax(1)
     if obj=='self':
      candidates[mode+'_wrong']=np.take_along_axis(z,effect[::-1],axis=-1).mean(0).argmax(1)
      candidates[mode+'_shuffle']=np.random.default_rng(19738+s).permutation(candidates[mode+'_'+obj])
   pred={}
   for obj in modes:
    f=dense(R/f'update_{s}_{obj}.npz')
    Z=f['base'];H=f['H']
    pred[obj+'_base']=Z[300:].astype('f')
    for mode in ('natural','active'):
     atoms=choose[mode]
     for n in (1,2,4,8,10,20,40,80):
      pred[f'{obj}_{mode}{n}']=refresh(Z,H,candidates[mode+'_self'],atoms[:n]).astype('f')
     pred[f'{obj}_{mode}_own']=refresh(Z,H,candidates[mode+'_'+obj],atoms).astype('f')
     if obj=='self':
      for variant in ['wrong','shuffle','itself']:
       guess=Z[atoms].argmax(1)if variant=='itself'else candidates[mode+'_'+variant]
       pred[f'{obj}_{mode}_{variant}']=refresh(Z,H,guess,atoms).astype('f')
      rep=atoms[:10]
      if mode=='active':
       v=dense(R/f'partition_{s}_self.npz')
       mapping=np.empty(10,int);mapping[v['ids'][rep]]=candidates['active_self'][:10]
       pred['self_cluster10']=np.eye(10)[mapping[v['ids'][300:]]].astype('f')
   np.savez_compressed(R/f'teach_{s}.npz',**candidates)
   np.savez_compressed(R/f'predict_{s}.npz',**pred)
  print(group,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
 if 'infer'in sys.argv:infer()
 else:select()
