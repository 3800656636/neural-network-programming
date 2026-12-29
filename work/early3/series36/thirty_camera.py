"""Synthetic anonymous scenes. Neither sensor training nor the dictionary solver imports this file."""
from stats36 import *
DIR=Path('data/words30');DIR.mkdir(exist_ok=True)
def scene(s):
 g=np.random.default_rng(8319746+s)
 axes=np.linalg.qr(g.normal(size=(12,2)))[0].T;shift=g.uniform(-3,3,12)
 theta=np.arange(6)*np.pi/3
 panels=np.stack([np.cos(theta),np.sin(theta)],axis=1)
 vel=(panels[None]*np.array([.70,1.1,1.5,1.9,2.30])[:,None,None]).reshape(-1,2)@axes
 def batch(n,extent):
  v=g.integers(30,size=n)
  pos=g.uniform(-extent,extent,(n,1,2))@axes+shift
  x=pos+np.arange(3)[None,:,None]*vel[v,None]+g.normal(0,.012,(n,3,12))
  return x.astype('f'),v
 frames={};vault={}
 for name,n in [('train',32768),('discover',4096),('feedback',8192),('held',8192)]:
  frames[name],vault[name]=batch(n,42 if name=='held'else 15)
 np.savez_compressed(DIR/f'camera_{s}.npz',**frames)
 np.savez_compressed(DIR/f'vault_{s}.npz',axes=axes,shift=shift,vectors=vel,**vault)
if __name__=='__main__':
 for s in range(6200,6209):scene(s)

