from thirty_world import *
# A newly drawn relation vocabulary. Only simulator and grader have access to the target block.
def make():
 z=np.random.default_rng(72810063)
 G=(z.random((64,11,30)).argsort(2)<15).astype(np.int8)
 a=z.random((64,11,30)).argsort(2);b=z.random((64,11,30)).argsort(2)
 while (a==b).any():
  u=(a==b).any(2);b[u]=z.random((u.sum(),30)).argsort(1)
 T=np.stack((a,b),2)
 old=produce()[1]
 assert len(np.unique(np.concatenate([T,old]).reshape(-1,30),axis=0))==2*11*256
 twinG=G.copy();twinT=T.copy()
 twinG[:,10]=G[:,0];twinT[:,10]=T[:,0]
 for s in range(6200,6209):
  rng=np.random.default_rng(s+49875131)
  db=np.load(where/f'vault_{s}.npz');voc=np.load(where/f'language_{s}.npz')['words']
  order=np.array([voc.tolist().index(w)for w in texts()])
  g,t=encode(G,T,order);gx,tx=encode(twinG,twinT,order)
  assert np.array_equal(order[:30],np.load(where/f'truth_{s}.npz')['actual'])
  gn,tn=gx.copy(),tx.copy()
  for j in range(len(tx)):
   block=T[j,0,0]
   u=next((a,b)for a in range(30)for b in range(a+1,30)if block[b]!=T[j,0,1,a]and block[a]!=T[j,0,1,b])
   i,h=order[300+np.array(u)]
   tn[j,0,i],tn[j,0,h]=tn[j,0,h],tn[j,0,i]
  oldbook=np.load(where/f'freshLanguage_{s}.npz')
  q0=oldbook['rule'][:,:,order[:30]].reshape(-1,30)
  assert len(np.unique(np.concatenate([q0,t[:,:,order[:30]].reshape(-1,30)]),axis=0))==256
  np.savez_compressed(where/f'robustLanguage_{s}.npz',guard=g,rule=t,doubleG=gx,doubleT=tx,nearG=gn,nearT=tn)
  v=db['vectors']
  k=rng.random((64,2,30)).argsort(2)
  pos=rng.uniform(-80,80,(64,2,30,2))@db['axes']+db['shift']
  x=(np.stack([pos-v[k],pos],3)+rng.normal(0,.012,(64,2,30,2,12))).astype('f')
  j=np.arange(64)[:,None,None]
  y=T[j,0,G[j,0,k[:,0,:,None]],k[:,1,None,:]]
  # Save simulator channels separately. Future outputs do not include lexical or class fields.
  np.savez_compressed(where/f'robustInput_{s}.npz',frames=x)
  noise=rng.random((7,64,30,30));err=rng.integers(30,size=noise.shape)
  raw=pos[:,0,:,None]
  def noisy(t,path):
   ans=np.where(noise<t,err,y[None])if t>0 else y[None]
   # Use independent continuous measurement noise for each physical observation.
   out=(raw[None]+v[ans]+rng.normal(0,.012,(*ans.shape,12))).astype('f')
   np.save(where/f'rb_{s}_{path}.npy',out)
  noisy(0,'clean');noisy(.1,'ten');noisy(.25,'quarter')
  print(s,flush=True)
if __name__=='__main__':make()

