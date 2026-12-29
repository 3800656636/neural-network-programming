"""Supply the specified utterance with two untranscribed replies. Only this simulator sees labels."""
import numpy as np
from pathlib import Path
F=Path('data/audio60');R=Path('raw/audio60')
def respond():
 for s in range(1,61):
  fold=(s-1)%6
  teacher=np.load(f'data/voiceGrader_{fold}.npz')
  pseudo=np.load(f'raw/voicePseudo_{fold}.npz')['exact4_0']
  key=np.load(F/f'keeper_{s}.npz')['digit']
  bank=np.load(f'raw/voiceNative_{fold}.npz')
  mel=np.load(f'data/voiceArrays_{fold}.npz')['E']
  fixed=np.load(R/f'selected_{s}.npz')
  archive={};response={}
  for case in ('natural','active'):
   ask=fixed[case]
   assert ask.shape==(80,) and len(np.unique(ask))==80 and max(ask)<300
   g=np.random.default_rng(7000210+s)
   x=np.stack([g.choice(np.flatnonzero(pseudo==w),size=80)for w in [7,0]])
   effect=(teacher['A'][x]<5).astype(int)
   goals=(key[ask][None]+np.where(effect,1,3))%10
   chosen=np.empty_like(goals)
   for k in range(10):
    yes=goals==k
    sel=g.permutation(np.flatnonzero(teacher['E']==k))
    chosen[yes]=np.resize(sel,yes.sum())
   response[case+'_A']=x
   for name,z in [('self',bank['E']),('random',bank['E_start']),('mel',mel)]:
    response[case+'_'+name]=z[chosen]
   archive[case]=chosen
   archive[case+'_goal']=goals
   archive[case+'_repeated']=np.array(chosen.size-len(np.unique(chosen)))
  np.savez_compressed(F/f'answers_{s}.npz',**response)
  np.savez_compressed(F/f'responsecheck_{s}.npz',**archive)
  if s%10==0:print('responded',s,flush=True)
if __name__=='__main__':respond()
