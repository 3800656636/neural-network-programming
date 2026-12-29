"""A new observation source for the independent-law test. The hidden codebook is private to the generator."""
from stats36 import *
from thirty_world import where,encode,texts
def provide(s,j,kind):
 # One new shared law, drawn once with fresh seed before inspecting its predictions.
 w=np.load(where/f'language_{s}.npz')['words']
 order=np.array([w.tolist().index(t)for t in texts()])
 random=np.random.default_rng(669853021)
 g=(random.random((1,11,30)).argsort(2)<15).astype('i1')
 u=random.random((1,11,30)).argsort(2);v=random.random((1,11,30)).argsort(2)
 while (u==v).any():
  k=(u==v).any(2);v[k]=random.random((k.sum(),30)).argsort(1)
 sig,F=encode(g,np.stack([u,v],axis=2),order)
 for z,q in [('boundText','rule'),('freshLanguage','rule'),('robustLanguage','rule'),('language','rule'),('deploy','rule')]:
  known=np.load(where/f'{z}_{s}.npz')[q][:,:,order[:30]].reshape(-1,30)
  for h in F[0][:,order[:30]]:assert not (known==h).all(1).any()
 raw=np.load(where/f'boundHidden_{s}.npz');iv=raw['ix'][j]
 vel=raw['v'];position=raw['pos'][j,0]
 R=F[0];tags=sig[0]
 src={}
 def observe(a,b):
  a,b=int(a),int(b)
  if (a,b)not in src:src[a,b]=np.random.default_rng(89518342+int(a)*30+int(b)+j*1031+s*79092)
  rng=src[a,b]
  dest=R[tags[order[iv[0,a]]],order[iv[1,b]]]
  c=int(np.argsort(order)[dest])
  assert 0<=c<30
  rate=dict(none=0.,ten=.10,quarter=.25,concentrated=.25)[kind]
  if rng.random()<rate:c=(c+1)%30 if kind=='concentrated'else rng.integers(30)
  return position[a]+vel[c]+rng.uniform(-.012*np.sqrt(3),.012*np.sqrt(3),12)
 return tags,R,observe

