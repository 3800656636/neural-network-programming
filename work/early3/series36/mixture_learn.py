"""Likelihood update in anonymous coordinates. Input selector never receives unobserved outcomes."""
from law_blind import PT,INV,N,table,predict
from frozen_numpy import *
from stats36 import *
import time
def extract(s):
 d=dense(f'models/dense_{s}.npz')
 obs=dense(f'data/mb_frames_{s}.npz')
 a=obs['camera'].reshape(-1,2,2,12)
 q=np.concatenate([sensor(z,d)for z in np.array_split(a.reshape(-1,2,12),24)])
 k=(unit(q.reshape(-1,72))@d['key'].T).argmax(1).reshape(64,192,2)
 delta=execute(d['write'],d)
 target=obs['future']-a[:,0,1].reshape(1,64,192,12)
 c=2*(target@delta.T)-(delta**2).sum(1)
 z=c.argmax(-1)
 _,g,f=dictionary(dense(f'data/mb_text_{s}.npz'))
 return 8*k[:,:,0]+k[:,:,1],z,table(g,f).reshape(8,8,64,2)
def entropy(p):return -(p*np.log(p)).sum(-1)
M=384
pgrid=.0125+.90*np.arange(M*2+1)/(M*2)
hgrid=-pgrid*np.log(pgrid)
single=entropy(np.array([.9125]+[.0125]*7));double=entropy(np.array([.4625,.4625]+[.0125]*6))
def select(rng,h,n,x):
 # Only past responses enter weights. h contains predictions in all possible word assignments.
 if n.max()>.999999:
  # Information gain drops below sampling resolution; inspect one of the remaining states at random.
  return rng.choice(np.flatnonzero(x>0))
 ids=np.searchsorted(np.cumsum(n),rng.random(M))
 y=h[:,np.minimum(ids,len(n)-1)]
 c=np.bincount((y+np.arange(64,dtype=np.int32)[:,None,None]*8).ravel(),minlength=64*8).reshape(64,8)
 margin=hgrid[c].sum(1)-(double+(single-double)*(y[:,:,0]==y[:,:,1]).mean(1))
 return int(np.argmax(np.where(x>0,margin+rng.random(64)*1.e-8,-1.)))
def trial(h,x,feedback,active,seed):
 g=np.random.default_rng(seed)
 n=np.bincount(x,minlength=64)
 lr=np.ones(N)/N
 log=0.
 hard=np.ones(N,dtype=bool)
 scale=np.array([.0125,.4625,.9125])
 out=[]
 for j in range(1,65):
  if active:
   u=select(g,h,lr,n)
   i=np.flatnonzero(x==u)[-n[u]];n[u]-=1
  else:i=j-1
  y=feedback(i)
  obs=h[x[i]]
  count=(obs[:,0]==y).astype('u1')+(obs[:,1]==y)
  lr*=scale[count]
  hard &= count>0
  p=lr.sum()
  log+=np.log(p*8);lr/=p
  jmax=lr.argmax()
  out.append((i,x[i],y,jmax,lr[jmax],log,int(hard.sum()),int(hard.argmax())))
 return np.array(out)
def run():
 panel=Path('raw/mblike');panel.mkdir(exist_ok=True)
 X,Y,F=map(np.stack,zip(*(extract(s)for s in range(6101,6109))))
 assert (F[0]==F).all()
 F=F[0]
 sym=np.broadcast_to(np.arange(8)[None,:,None],(8,8,2))
 def allpred(F):return np.stack([predict(F,np.arange(N),a)for a in range(64)])
 backup=allpred(sym)
 names=['clean','ten','quarter','uniform','unrelated','symmetric']
 t=time.time()
 for a in range(64):
  target=panel/f'p_{a:02d}.npz'
  if target.exists():continue
  real=allpred(F[:,:,a]);unrelated=allpred(F[:,:,(a+1)%64])
  out=[]
  for r in range(8):
   x=X[r,a]
   z=Y[r,:,a]
   for j,tag in enumerate(names):
    ix=[0,1,2,3,0,4][j]
    matrix=backup if j==5 else(unrelated if j==4 else real)
    for m in (0,1):
     out.append(trial(matrix,x,lambda i:z[ix,i],m,12763486+r+71163*a))
  data=np.stack(out).reshape(8,6,2,64,8)
  assert np.isfinite(data).all()
  np.savez_compressed(target,trace=data,names=names)
  print(a,round(time.time()-t,2),flush=True)
if __name__=='__main__':run()

