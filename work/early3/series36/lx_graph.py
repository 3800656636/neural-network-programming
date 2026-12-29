from lx_tree import *
from lx_words import unit
from scipy.special import softmax
def edge(x):
 keep=~np.eye(len(x),dtype=bool);a=x[keep]
 v=np.zeros_like(x);v[keep]=((a-a.mean())/max(a.std(),1e-9)).clip(-3,3)
 return v
def getidx(s,k):return np.load(o/'anonym'/f'i{s}_{k}.npy').astype('i')
def std(x,axis=1):
 return ((x-x.mean(axis,keepdims=True))/x.std(axis,keepdims=True).clip(.0001)).clip(-3,3)
def proxy(d,s):
 # Only action histories and internal responses supply weak hypotheses. No state labels.
 occ=(d['local'][s]>=0).reshape(-1,16,2,320).sum(-1)
 a,b=std(np.log1p(occ[:,:,0])),std(np.log1p(occ[:,:,1]))
 y=d['read'][s].reshape(-1,16,7)
 stay,brief,travel,twist,rotate,pure,curve=std(y).transpose(2,0,1)
 acts=d['a'].reshape(-1,16,4,3,2)
 v=unit(acts[:,:,-1].mean(2));u=unit(acts[:,:,:3].mean((2,3)))
 along=(u*v).sum(-1);cross=u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
 # Screen coordinates, positive turn from heading is right.
 change=b-a
 strength=std(np.linalg.norm(acts[:,:,-1,0],axis=2))
 return np.stack([stay,brief,travel,twist,rotate,pure,curve,
  stay+a,a+brief-b,b-a-.5*stay,-a-b,
  travel+.4*strength,-abs(travel+.35)+.25*a-.4*strength,
  stay+travel,a-b,change+.3*travel,abs(cross)-abs(along),along,-along,-cross,cross],-1)
def build(s):
 tree=np.load(o/f'tree{s}.npz');c=tree['centers'].astype('d');n=len(c)
 r=range(s*256,(s+1)*256,8)
 idx=np.concatenate([getidx(s,k)for k in r]).reshape(-1,320)
 hist=np.zeros((len(idx),n+1),'f');np.add.at(hist,(np.arange(len(idx))[:,None],idx),1);hist=hist[:,:n]
 x=(hist>0).astype('d');p=x.mean(0);co=x.T@x/len(x)
 def term(q,r):return q*np.log(q.clip(1e-12)/r.clip(1e-12))
 mi=term(co,np.outer(p,p))+term(p[:,None]-co,np.outer(p,1-p))+term(p-co,np.outer(1-p,p))+term(1-p-p[:,None]+co,np.outer(1-p,1-p))
 mi/=np.sqrt(np.outer(mi.diagonal(),mi.diagonal()).clip(1e-10))
 co/=np.sqrt(np.outer(p,p).clip(1e-10))
 f=np.load(o/f'intervention{s}.npz');links=f['links'];d=f['energy']
 edges=np.stack([edge(a)for a in [unit(c)@unit(c).T,co,mi,np.log1p(links+links.T)]])
 B=edge(edges.mean(0));w=np.load(o/'vocab.npz')['vectors'];A=edge(w@w.T)
 V=np.concatenate([proxy(data(k),s) for k in r]);Y=std(V).reshape(len(x),-1)
 h=np.sqrt(hist).reshape(-1,16,n).astype('d');X=(h-h.mean(1,keepdims=True)).reshape(len(x),n)
 U=unit(Y.T)@unit(X.T).T
 # Frequency of the exact same site across scenes and response to changing commands
 base=np.zeros((320,n+1));np.add.at(base,(np.arange(320)[None],idx),1)
 stability=base[:,:n].max(0)/len(idx)
 variation=np.mean(h.var(1),0);context=h.mean(1).var(0)
 interaction=(tree['root']>=128)
 env=np.stack([std(np.log(stability+.001),0)-std(np.log(variation+.001),0),
  std(np.log(variation+.001),0)+std(np.log(d+1e-8),0),
  std(np.log(context+.001),0)-std(np.log(variation+.001),0),interaction*3+std(np.log(1e-8+d),0)])
 prior=np.vstack([std(U),std(env)])
 prior[:,f['cnt']<5]-=2
 q0=softmax(prior,axis=1);q=q0
 for i in range(64):
  v=.5*q+.5*softmax(prior+A@q@B/len(w),axis=1)
  diff=abs(v-q).max();q=v
  if diff<1e-7:break
 print('graph',s,i,diff,'top3 distinct',len(np.unique((-q).argsort(1)[:,:3])),flush=True)
 np.savez(o/f'graph{s}.npz',A=A,B=B,U=prior,q=q,centers=c,word=w,roots=tree['root'],Y=Y,hist=hist,stability=stability,variation=variation,context=context)
if __name__=='__main__':
 for s in [0,1]:build(s)
