from discover import *
def programs(sub):
 # -1 means proceed with the original update
 P=[(-1,-1,-1)]
 for n in [1,2,3]:
  for order in itertools.permutations(sub,n):
   for pos in itertools.combinations(range(3),n):
    f=[-1]*3
    for i,u in zip(pos,order):f[i]=int(u)
    P.append(tuple(f))
 return np.array(P)
def split(P):
 count=(P>=0).sum(1);triple=np.flatnonzero(count==3)
 groups,g=np.unique(np.sort(P[triple],axis=1),axis=0,return_inverse=True)
 pick=np.random.default_rng(1507).permutation(len(groups))
 test=triple[np.isin(g,pick[:len(groups)//2])]
 pool=np.setdiff1d(triple,test)
 return np.flatnonzero(count<3),pool,test
@torch.inference_mode()
def act(n,x,P,chunk=16000,detail=False):
 P=np.asarray(P);a=np.load(n+'.npz');net=netof(n);c=T(a['c']);slot=torch.tensor(a['slot'],device=device);t=float(a['temp'])
 x=T(x);N=len(x);h,ms,v=trace(net,x)
 b=soft(v[:,3],c,t);pr=net.read(ms[:,4].reshape(-1,2,2,net.d));rows=[]
 bs=max(1,chunk//N)
 for j in range(0,len(P),bs):
  cmds=torch.as_tensor(P[j:j+bs],device=device);B=len(cmds)
  H=tuple(s.repeat(B,1,1)for s in h)
  m=net.empty(H[0])
  ix=torch.arange(B,device=device)
  for r in range(3):
   m,_=net.step(H,m);m=m.view(B,N,4,net.d);q=cmds[:,r];s=slot[q]
   m[ix,:,s]=torch.where((q>=0)[:,None,None],c[q,None,:],m[ix,:,s])
   m=m.view(-1,2,2,net.d)
  m,g=net.step(H,m)
  response=soft(g.flatten(1,2),c,t).reshape(B,N,-1)-b[None]
  bp=(net.read(m).view(B,N,20,2)-pr[None]).mean(2)*100
  res=torch.cat([response,bp],2)
  rows.append(ar(res if detail else res.mean(1)))
 return np.concatenate(rows)
def dev():
 for n in names:
  a=np.load(n+'.npz');P=programs(a['sub']);known,pool,test=split(P)
  hit=np.r_[known,pool];y=act(n,D['dev'],P[hit])
  Y=np.full((len(P),y.shape[1]),np.nan,dtype='f');Y[hit]=y;Y[0]=0
  np.savez_compressed(n+'_train.npz',P=P,Y=Y,known=known,pool=pool,test=test)
  print(n,len(known),len(pool),len(test),y.std(),flush=True)
if __name__=='__main__':dev()

