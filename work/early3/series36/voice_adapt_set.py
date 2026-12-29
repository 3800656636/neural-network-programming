"""Context experiment. The simulator uses metadata only for arranging the answer recordings."""
from stats36 import *
def setup():
 d=np.load('data/voicePrograms.npz');names=d['names'];op=d['operator']
 g=np.random.default_rng(6901320)
 old=set(map(tuple,np.load('data/voiceProgramTruth.npz')['T'].reshape(-1,10)))
 U=[]
 for i in range(128):
  pair=[]
  for branch in (0,1):
   while True:
    a=g.permutation(10)
    if tuple(a)not in old and (not branch or(np.array(pair[0])!=a).all()):break
   pair.append(a);old.add(tuple(a))
  U.append(pair)
 V=np.stack(U)
 guard=(g.random((128,10)).argsort(1)<5)
 commands=np.array([['若'+names[q]+'则'+names[r]for q,r in enumerate(row)]for row in V.reshape(-1,10)]).reshape(128,2,10)
 np.savez_compressed('data/voiceAP.npz',groups=np.stack([names[r]for r in guard]),commands=commands,names=names)
 np.savez_compressed('data/voiceATruth.npz',g=guard.astype(int),T=V)
 for fold in range(6):
  y=np.load(f'data/voiceGrader_{fold}.npz')
  src=np.load(f'raw/voicePseudo_{fold}.npz')['exact4_0']
  prior=np.array([np.flatnonzero(src==j)[0]for j in [7,0]])
  hidden=y['A'][prior]
  requirement=op[(hidden<5).astype(int)[:,None],y['V'][:80][None,:]]
  answer=np.empty_like(requirement)
  for j in range(10):
   chosen=req= (requirement==j)
   available=g.permutation(np.flatnonzero(y['E']==j))
   assert len(available)>=int(req.sum())
   answer[chosen]=available[:int(req.sum())]
  assert len(np.unique(answer))==160
  feature=np.load(f'raw/voiceNative_{fold}.npz')
  raw=np.load(f'data/voiceArrays_{fold}.npz')
  np.savez_compressed(f'data/voiceChallenge_{fold}.npz',self=feature['E'][answer],random=feature['E_start'][answer],raw=raw['E'][answer],A=prior)
  np.savez_compressed(f'data/voiceArchive_{fold}.npz',answer=answer,rule=hidden)
  print(fold,len(np.unique(answer)),int(np.bincount(requirement.ravel()).max()),flush=True)
if __name__=='__main__':setup()
