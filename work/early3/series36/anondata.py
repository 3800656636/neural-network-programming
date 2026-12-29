# Data generator in a separate process. Training consumes events.npz only. No language file or orientation table is produced for the model.
import numpy as np
from pathlib import Path
seeds=[6101,6102,6103,6104,6105,6106,6107,6108]
natural=np.array([[1,0],[-1,0],[0,1],[0,-1]],float) # vocabulary axes, accessible only to the simulator and scoring
movement=np.concatenate([natural,2*natural],axis=0)
def build():
 for i,s in enumerate(seeds):
  r=np.random.default_rng(732010+s)
  axes=np.linalg.qr(r.normal(size=(12,12)))[0][:,:2].T
  shift=r.normal(size=(1,12));noise=.011
  def sample(n,ood=False):
   x=r.uniform(-9,9,(n,2))
   if ood:x+=np.sign(x)*14
   k=r.integers(len(movement),size=n)
   v=movement[k]
   traj=np.stack([x-v,x,x+v],1)
   raw=traj@axes+shift+r.normal(scale=noise,size=(n,3,12))
   return raw.astype('float32'),k
  train,_=sample(16384);discover,which=sample(4096)
  feedback,tags=sample(4096);held,test=sample(4096,True)
  # A separate archive with semantic truth, including indices for anchoring in guided-only conditions.
  np.savez_compressed(f'data/anon_{s}.npz',train=train,discover=discover,feedback=feedback,held=held)
  np.savez_compressed(f'data/vault_{s}.npz',which=which,tags=tags,test=test,axes=axes,shift=shift,movement=movement)
if __name__=='__main__':build()
