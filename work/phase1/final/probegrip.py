"""Controlled single skills. Visual-only records kept in a separate file from the physical audit."""
from world import *
from arm import Arm,paths
from calibrate import targets
class Witness:
 # Evaluation only. No access from any actor or discovery process.
 def __init__(self,e,obj):
  self.e=e;self.body=e.objs[obj];m=e.m
  self.mask=set(i for i in range(m.ngeom)if (m.body(m.geom_bodyid[i]).name or '').startswith(obj))
  assert self.mask
  self.fingers=[set(i for i in range(m.ngeom)if ('gripper0_finger%d_'%k)in (m.geom(i).name or ''))for k in (1,2)]
  assert all(self.fingers)
  self.origin=self.pos();self.audit=[]
 def pos(self):return self.e.sim.data.body_xpos[self.body].copy()
 def measure(self):
  finger=[0,0];touch=0
  for c in self.e.sim.data._data.contact:
   u,v=int(c.geom1),int(c.geom2)
   if u in self.mask:v0=v
   elif v in self.mask:v0=u
   else:continue
   touch+=1
   for j,ids in enumerate(self.fingers):
    if v0 in ids:finger[j]+=1
  pt=self.pos()
  self.audit.append([*finger,touch,*pt,*self.e.obs()[:3],self.e.obs()[-1]])
 def summary(self):
  v=np.asarray(self.audit);lift=v[:,5]-self.origin[2];hit=(v[:,:2]>0).all(1)
  return dict(held=bool(np.mean((lift>.045)&hit)>=.8),height=float(np.mean(lift)),bilateral=float(hit.mean()),aperture=float(v[:,-1].mean()),raw=v.round(7).tolist())
class Camera:
 def __init__(self,e):
  self.frames=[];self.ctx=e
 def step(self,u):
  o=self.ctx.step(u);self.frames.append(self.ctx.rgb())
  return o
 def observe(self,count=10,grip=1,witness=None):
  rgb=[];o=[]
  for j in range(count):
   self.ctx.step(np.r_[np.zeros(6),grip])
   if witness:witness.measure()
   if j%4 in (0,1):rgb.append(self.ctx.rgb())
  return np.stack(rgb)
def attempt(arm,key,shift,cfg=None):
 k=targets[key];arm.plan(k,shift,cfg);arm.reach();arm.lift()
 # Return to an invariant pose before querying. Never branch on gripper position.
 arm.plan(k,(0.,0.),cfg);arm.move(15,1,hold=5)
def record(e,key,ep,shift,mode='demo',cfg=None):
 e.reset(ep,mode)
 witness=Witness(e,names[key]);cam=Camera(e)
 for i in range(10):e.step(np.r_[np.zeros(6),-1])
 arm=Arm(e.obs,e.step);attempt(arm,key,shift,cfg)
 scene=cam.observe(witness=witness)
 # All input frames have now been sealed. Same forward probe motion for every case.
 nxt=[]
 for j in range(4):
  e.step(np.array([0.,.32,0.,0.,0.,0.,1.]))
  if j>=2:nxt.append(e.rgb())
 # Reference phase to resolve orientation by an unlabeled release action.
 opening=cam.observe(14,grip=-1)
 return dict(observe=scene,future=np.stack(nxt),opened=opening[-6:]),witness.summary()
def collect(key,split='fit'):
 env=Trial(key);dest=D/'grip'/split;dest.mkdir(exist_ok=True,parents=True)
 audit=R/'protected'/split;audit.mkdir(exist_ok=True,parents=True)
 raw=[];t=time.time()
 try:
  sketches={'fit':(0,40,3,4510),'dev':(40,45,5,3917),'verify':(53021,53101,2,3521)}
  lo,hi,reps,seed=sketches[split]
  for ep in range(lo,hi):
   for j in range(reps):
    # Fractions of a radial sweep. Outcome is never consulted.
    rng=np.random.default_rng(seed+ep*397+j)
    radius=(0. if j==0 else rng.uniform(.035,.072) if j==1 else rng.uniform(.009,.041))
    angle=rng.uniform(0.,np.pi*2);o=radius*np.array([np.cos(angle),np.sin(angle)])
    fid=f'{key}_{ep:05d}_{j}'
    if (dest/(fid+'.npz')).exists():continue
    obs,gold=record(env,key,ep,o,'sample' if split=='verify' else 'demo')
    save(audit/(fid+'.json'),dict(ep=ep,trial=j,shift=o.tolist(),**gold))
    np.savez_compressed(dest/(fid+'.npz'),**obs)
   if (ep-lo)%5==0:print(key,split,ep,round(time.time()-t,1),flush=True)
 finally:env.close()
if __name__=='__main__':collect(*sys.argv[1:])
