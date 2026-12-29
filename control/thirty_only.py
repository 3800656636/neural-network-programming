"""Pure offline execution from proposition arrays, frozen gate + decoder and new memories."""
from frozen_numpy import *
def go(p,d,idx,mode):
 k,h,t,u=[d[f'M{idx}_{j}']for j in range(4)]
 scale=d['scale'];L,n=k.shape[:2]
 def reduced(x):
  if mode=='half':return x.astype('f2').astype('f')
  if mode=='int8':
   r=np.abs(x).max((-1,-2),keepdims=True)/127
   return (x/r).round().astype('i1')*r
  return x
 k,h,t,u=map(reduced,(k,h,t,u))
 A=unit(p[:,0]);B=unit(p[:,1])
 if mode=='noA':A=A*0
 if mode=='noB':B=B*0
 if mode=='toggle':h=-h
 if mode=='weak':scale=32.
 if mode=='twice':scale=scale*2
 flag=softmax((A@k.swapaxes(1,2))*scale)@h
 out=[]
 for j in range(L):
  query=np.concatenate([np.tile(B[j],(n,1)),np.repeat(flag[j],n,axis=0)],1)
  scores=softmax((query@t[j].T)*scale)
  out.append(execute(scores@u[j],d).reshape(n,n,12))
 return np.stack(out)
def run():
 d=dense('pack.npz')
 p=d['p']
 out={'B':execute(p[:,1],d).reshape(*p[:,1].shape[:2],12),'A':execute(p[:,0],d).reshape(*p[:,0].shape[:2],12)}
 for k in sorted(d):
  if k.startswith('M')and k.endswith('_0'):
   idx=k[1:-2]
   for mode in ['main','noA','noB','toggle','weak','twice','half','int8']:
    out[mode+'_'+idx]=go(p,d,idx,mode)
    assert np.isfinite(out[mode+'_'+idx]).all()
 np.savez('reply.npz',**out)
if __name__=='__main__':run()
