"""Compiler and floating program. No access to the grader, recording IDs or any label source."""
from frozen_numpy import *
from pathlib import Path
from voice_write import hidden
F=Path('data/audio60');R=Path('raw/audio60')
def compile_text():
 a=dense(F/'requests.npz')
 d={str(w):j for j,w in enumerate(a['terms'])}
 g=np.stack([np.isin(a['terms'],p)for p in a['branches']]).astype('f')
 t=np.full((128,2,10),-1)
 for l,line in enumerate(a['cmd']):
  for h,branch in enumerate(line):
   for z in branch:
    x,y=z[1:].split('则')
    assert z[0]=='若'
    t[l,h,d[x]]=d[y]
 assert (np.sort(t,axis=-1)==np.arange(10)).all()
 return g,np.eye(10,dtype='f')[t]
def read_pair(score,ix,flag,body,mask=None):
 # Removing one source is implemented by replacing its digit weights by the uniform distribution.
 a,b=score[ix[:,0]],score[ix[:,1]]
 if mask=='noA':a=np.full_like(a,.1)
 if mask=='noB':b=np.full_like(b,.1)
 gate=(a*flag[:,None,:]).sum(-1,keepdims=True)
 w=(b@body[:,0])*(1-gate)+(b@body[:,1])*gate
 assert np.max(np.abs(w.sum(-1)-1))<2e-5
 return w
def run():
 g,t=compile_text()
 for s in range(1,61):
  dest=R/f'run_{s}.npz'
  if dest.exists():continue
  fold=(s-1)%6
  prefix=np.load(f'models/say_{fold}.npz')['code'].reshape(10,144)
  device=dense(f'models/voiceOutput_{fold}.npz')
  scores=dense(R/f'predict_{s}.npz')
  ids=np.load(R/'textOnly_self.npz')['ids'][s-1,300:]
  text=np.load(R/'textOnly_self.npz')['candidates'][1,s-1,0]
  rng=np.random.default_rng(590115+s)
  ix=np.array([[rng.permutation(200),rng.permutation(200)]for _ in range(128)])
  bundle={'ix':ix}
  weights={}
  for case in ['base','natural80','active80','natural_shuffle','noA','noB','wordsOnly','cluster10','raw80']:
   label='natural80'if case in ['noA','noB']else case
   if case=='wordsOnly':x=np.eye(10,dtype='f')[text[ids]]
   elif case=='raw80':x=scores['mel_natural80']
   else:x=scores['self_'+label]
   w=read_pair(softmax(x*20),ix,g,t,case)
   content=w@prefix
   states=np.concatenate([hidden(q,device)for q in np.array_split(content.reshape(-1,144),4)]).reshape(128,200,48)
   bundle[case]=states
   weights[case]=w.argmax(-1).astype('i1')
   assert np.isfinite(states).all()
  np.savez_compressed(R/f'hard_{s}.npz',**weights)
  np.savez(dest,**bundle)
  if s%5==0:print('programs',s,flush=True)
if __name__=='__main__':run()
