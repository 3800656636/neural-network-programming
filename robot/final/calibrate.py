"""Autonomous hand translation sweeps. Same single-skill starts, no simulator state or success labels."""
from world import *
from arm import Arm,Rot,paths
from PIL import Image
targets={'cup':0,'pan':1,'stove':2,'bowl':3}
def waypoint(name):
 if name=='bowl':w=np.array(next(x['mean']for x in read(Path('lab/memory/templates_A.json'))if x['toggle']))
 else:w=np.array(paths[targets[name]]['way'])
 p=w[11,:3]+np.array([0.,0.,.14]);r=Rot.from_rotvec(w[11,3:6])
 return w,p,r
def center(arm,name):
 w,p,r=waypoint(name)
 if np.linalg.norm(arm.last-w[0,:3])>.065:arm.go(w[0,:3],Rot.from_rotvec(w[0,3:6]))
 arm.go(w[4,:3],Rot.from_rotvec(w[4,3:6]))
 arm.go(p,r,hold=7)
 return p,r
def look(e):
 # Paired, consecutive, causal frames from the two existing simulator cameras.
 frames=[]
 for j in range(2):
  e.step(np.r_[np.zeros(6),-1]);frames.append(np.stack([e.rgb(),e.rgb('robot0_eye_in_hand')]))
 return np.stack(frames,axis=1)
def collect(name,ids,preview=False):
 e=Trial(name);dest=D/'sweep';dest.mkdir(exist_ok=True)
 try:
  t=time.time()
  for i in ids:
   path=dest/f'{name}{i}.npz'
   if path.exists():continue
   e.reset(i,'demo')
   for _ in range(10):e.step(np.r_[np.zeros(6),-1])
   a=Arm(e.obs,e.step);p,r=center(a,name)
   starts=[look(e)];ee=[e.obs()[:3]];rng=np.random.default_rng(i*275+158)
   if preview:
    for j in range(2):Image.fromarray(starts[0][j,1]).save(dest/f'{name}{j}.png')
    continue
   # Relative self-motion only. No object or task progress labels.
   theta=rng.uniform(0,1.57);v=np.array([np.cos(theta),np.sin(theta)])
   for k in range(4):
    d=v*rng.uniform(.018,.034)
    a.go(p+np.r_[d,0.],r,hold=5);starts.append(look(e));ee.append(e.obs()[:3])
    v=np.array([-v[1],v[0]])
   np.savez_compressed(path,obs=np.stack(starts),ee=np.stack(ee))
   if i%5==0:print(name,i,round(time.time()-t,2),flush=True)
 finally:e.close()
if __name__=='__main__':
 for t in sys.argv[2:]:
  preview=sys.argv[1]=='preview'
  collect(t,range(1 if preview else 45),preview)
