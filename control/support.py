from frozen_numpy import *
def calibrate(x,y,d):
 x=x.copy();U=np.eye(72,dtype='f')*.01
 for j in range(3):
  e=y-execute(x,d)
  pos=execute(x[:,None]+U,d)
  neg=execute(x[:,None]-U,d)
  jac=((pos-neg)/.02).reshape(-1,72,12)
  inv=jac.swapaxes(1,2)@jac+.0001*np.eye(12,dtype='f')
  x+=(jac@np.linalg.solve(inv,e[:,:,None]))[:,:,0]
 return x
def separate(G,T,x,y,visited):
 def output(z):
  ids=np.full(len(G),-1)
  ids[z]=np.arange(len(z))
  return ids[T[G[z][:,None],z[None]]]
 a,b=output(x),output(y)
 diff=((a!=b)|(a<0)|(b<0))&~visited
 if not diff.any():return None
 score=diff.sum(0)[None,:]+diff.sum(1)[:,None]
 return np.unravel_index(np.where(diff,score,-1).argmax(),a.shape)
