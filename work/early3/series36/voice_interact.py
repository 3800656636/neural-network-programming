"""A hidden response simulator, using original FSDD labels only to select an actual past recording."""
from stats36 import *
def prompts():
 rng=np.random.default_rng(93841881)
 d=np.arange(10)
 g=(d<5).astype('i1');T=np.stack([(d+3)%10,(d+1)%10])
 assert np.all(T[0]!=T[1])
 names=np.array(list('零一二三四五六七八九'))
 def commands():
  m=128
  u=rng.random((m,10)).argsort(1);v=rng.random((m,10)).argsort(1)
  while True:
   invalid=(u==v).any(1)
   if not invalid.any():break
   v[invalid]=rng.random((invalid.sum(),10)).argsort(1)
  tbl=np.stack([u,v],axis=1)
  assert len(set(map(tuple,tbl.reshape(-1,10))))==256
  assert not set(map(tuple,tbl.reshape(-1,10)))&set(map(tuple,T))
  tag=(rng.random((m,10)).argsort(1)<5)
  return tag,tbl
 group,tbl=commands()
 words=np.array([['若'+names[i]+'则'+names[val]for i,val in enumerate(row)]for row in tbl.reshape(-1,10)]).reshape(128,2,10)
 np.savez_compressed('data/voicePrograms.npz',names=names,trigger=g,operator=T,groups=np.stack([names[u]for u in group]),commands=words)
 np.savez_compressed('data/voiceProgramTruth.npz',g=group.astype(int),T=tbl)
def response(fold,shift=0):
 db=np.load(f'data/voiceGrader_{fold}.npz')
 a=db['A'];r=db['R']
 rng=np.random.default_rng(988154+shift*13141521+fold)
 z=rng.integers(len(a))
 def effect(x,y):
  return (a[y]+np.where(a[x]<5,1,3))%10
 dest=effect(z,np.arange(len(a)))
 idx=np.stack([np.flatnonzero(r==i)for i in range(10)])
 probe=idx[dest[:,None],rng.integers(50,size=(len(dest),16))]
 # The learner observes only frozen propositions for each response, never filenames, digits or indices.
 def enter(R):return R[probe]
 domain=np.stack([np.flatnonzero(a==i)for i in range(10)])
 ref=rng.integers(150,size=(len(a),len(a)),dtype=np.uint8)
 def follow(i,j,A):
  return A[domain[effect(i,j),ref[i,j]]]
 return enter,follow
if __name__=='__main__':prompts()
