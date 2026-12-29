# Synthetic independent corpora. Only this generative module and the final judge see the hidden world definition.
from sensor import *
from anondata import movement
vocab=np.array([w+'向'+d for w in ['慢','快']for d in ['右','左','上','下']])
N=16;L=8192
def matrices(r,n):
 q=r.gamma(.55,1,(n,8,8))+.004
 for _ in range(120):
  q/=q.sum(axis=2,keepdims=True);q/=q.sum(axis=1,keepdims=True)
 assert np.allclose(q.sum(1),1,atol=1e-7) and np.allclose(q.sum(2),1,atol=1e-7)
 return q
def sample(r,P):
 n=len(P);x=r.integers(8,size=n)
 cum=P.cumsum(2);cum[:,:,-1]=1;z=r.random((L,n));idx=np.arange(n)
 hist=[x]
 for v in z:
  x=(cum[idx,x]<v[:,None]).sum(1)
  hist.append(x)
 return np.stack(hist,axis=1)
@torch.inference_mode()
def observe(net,centers,book,s,r,k):
 # Velocity holds for two frames. Generate fresh starting positions. Each interval is a fresh short sensor clip.
 d=np.load(f'data/vault_{s}.npz');a=d['axes'];b=d['shift']
 yy=movement[k].reshape(-1,2)
 n=len(yy);x=r.uniform(-15,15,(n,2))
 z=torch.from_numpy(((x[:,None,:]+np.array([-1.,0.])[None,:,None]*yy[:,None,:])@a+b+r.normal(scale=.011,size=(n,2,12))).astype('float32'))
 ids=[]
 for val in z.split(4096):
  p=net(val,True)[1]
  code=membership(p,centers).numpy()
  ids.extend([book.get(tuple(row),-1)for row in code])
 return np.asarray(ids,dtype=np.int16).reshape(k.shape)
def run():
 for s in seeds:
  dest=Path(f'data/stories_{s}.npz')
  if dest.exists():continue
  laws=np.random.default_rng(610910+s);lang=np.random.default_rng(610932+s);sensors=np.random.default_rng(610956+s)
  P=matrices(laws,N);R=matrices(laws,N);U=np.full_like(R,1/8)
  A=sample(lang,P);A2=sample(lang,R);A0=sample(lang,U)
  B=sample(sensors,P);B0=sample(sensors,U);Bh=sample(sensors,.5*P+.5*R)
  d=np.load(f'raw/motif_{s}.npz');c=torch.from_numpy(d['centers'])
  book={tuple(v):i for i,v in enumerate(d['words'])};net=get(s)
  decode=lambda y:observe(net,c,book,s,sensors,y)
  b=decode(B);b0=decode(B0);bh=decode(Bh)
  print(s,'unseen',int((b<0).sum()),int((b0<0).sum()),int((bh<0).sum()),flush=True)
  assert (b>=0).all() and (b0>=0).all() and (bh>=0).all()
  # Do not serialize actual hidden indices, physical laws or other parallel examples into the alignment input.
  atomicnp(dest,Chinese=vocab[A],other=vocab[A2],uniform=vocab[A0],motion=b,uniformMotion=b0,drift=bh)
  # Evaluation archive never imported by matching or flow training.
  atomicnp(f'data/judge_stories_{s}.npz',b=B,b0=B0,bh=Bh,vocabulary=vocab)
if __name__=='__main__':run()
