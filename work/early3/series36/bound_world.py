"""Separate generator for the bounded measurement-error trial. The solver sees no simulator indices."""
from thirty_world import encode,texts,where,produce
from stats36 import *
def make():
 r=np.random.default_rng(55578061)
 G=(r.random((64,11,30)).argsort(2)<15).astype(np.int8)
 u=r.random((64,11,30)).argsort(2);v=r.random((64,11,30)).argsort(2)
 while (u==v).any():
  k=(u==v).any(2);v[k]=r.random((k.sum(),30)).argsort(1)
 T=np.stack([u,v],2)
 assert len(np.unique(np.concatenate([produce()[1],T]).reshape(-1,30),axis=0))==256*22
 bound=.012*np.sqrt(3.)
 for s in range(6201,6209):
  rng=np.random.default_rng(590871+s)
  lang=np.load(where/f'language_{s}.npz')
  db=np.load(where/f'vault_{s}.npz')
  order=np.array([lang['words'].tolist().index(w)for w in texts()])
  g,t=encode(G,T,order)
  old=[np.load(where/f'{mark}Language_{s}.npz')['rule'][:,:,order[:30]]for mark in ('fresh','robust')]
  assert len(np.unique(np.concatenate([*old,t[:,:,order[:30]]]).reshape(-1,30),axis=0))==384
  np.savez_compressed(where/f'boundText_{s}.npz',guard=g,rule=t)
  ix=rng.random((64,2,30)).argsort(2)
  pos=rng.uniform(-70,70,(64,2,30,2))@db['axes']+db['shift']
  s0=db['vectors'][ix]
  frames=(np.stack([pos-s0,pos],axis=3)+rng.uniform(-bound,bound,(64,2,30,2,12))).astype('f')
  np.savez_compressed(where/f'boundInput_{s}.npz',frames=frames)
  j=np.arange(64)[:,None,None]
  ans=T[j,0,G[j,0,ix[:,0,:,None]],ix[:,1,None,:]]
  np.savez_compressed(where/f'boundHidden_{s}.npz',v=db['vectors'],pos=pos,ix=ix,ans=ans)
 print('ready',flush=True)
def observer(s,j,kind):
 z=np.load(where/f'boundHidden_{s}.npz')
 v=z['v'];target=z['ans'][j];base=z['pos'][j,0]
 sources={};rate=dict(none=0.,ten=.1,quarter=.25,concentrated=.25)[kind]
 def observe(a,b):
  # The generator never looks at the caller's current belief or the candidate vocabulary.
  if (a,b)not in sources:sources[a,b]=np.random.default_rng(9538593+int(a)*30+int(b)+j*1024+s*100000)
  rng=sources[a,b]
  y=target[a,b]
  u=rng.random();other=rng.integers(30)
  if u<rate:y=(y+1)%30 if kind=='concentrated'else other
  return base[a]+v[y]+rng.uniform(-.012*np.sqrt(3),.012*np.sqrt(3),12)
 return observe
if __name__=='__main__':make()
