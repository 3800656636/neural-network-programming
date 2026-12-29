"""Tracking controller for skill paths from individual motion families. No scene-specific state."""
from registry import *
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from motor import interpolate
paths=read(M/'paths.json')
class Arm:
 def __init__(self,sense,step):
  self.sense=sense;self.step=step
  u=sense();self.last=u[:3];self.turn=Rot.from_quat(u[3:7]);self.n=0;self.ticks=[];self.poses=[]
 def go(self,pt,R,grip=-1,n=0,hold=0,v=.0075,ang=.045):
  if not n:
   n=max(2,int(np.ceil(max(np.linalg.norm(pt-self.last)/v,(R*self.turn.inv()).magnitude()/ang))))
  for q,r in [*interpolate(self.last,self.turn,pt,R,n)]+[(pt,R)]*hold:
   o=self.sense()
   dp=q-o[:3];dr=(r*Rot.from_quat(o[3:7]).inv()).as_rotvec()
   a=np.r_[dp*38.,dr*3.8,grip];a[:6]=np.clip(a[:6],-.85,.85)
   y=self.step(a);self.n+=1;self.ticks.append(y.copy())
  self.last=pt;self.turn=R
 def hold(self,grip=1,n=5):self.go(self.last,self.turn,grip,n=n)
 def move(self,i,grip=-1,**kw):
  self.go(self.p[i],self.r[i],grip,**kw)
  self.poses.append((i,self.n,self.sense().copy()))
 def plan(self,k,shift=(0.,0.),cfg=None):
  pol=paths[k];self.kind=pol['word'];W=np.array(pol['way'])
  self.k=k;self.cfg=g=cfg or {}
  self.p=W[:,:3].copy();self.r=Rot.from_rotvec(W[:,3:6])
  self.twist=self.kind=='原地旋转';self.near=self.kind=='近移放'
  off=np.r_[shift,0.]+g.get('offset',[0.,0.,0.])
  scale=np.interp(np.arange(22),[0,6,13,17],[0.,1.,1.,0.])if not self.twist else np.interp(np.arange(22),[0,7],[0.,1.])
  self.p+=np.outer(scale,off)
  self.p+=np.outer(np.interp(np.arange(22),[0,17,21],[0.,0.,1.]),g.get('drop',[0.,0.,0.]))
  if 'rot'in g:
   self.r=Rot.from_rotvec(np.outer(scale,g['rot']))*self.r
  if self.twist:
   self.r=Rot.from_rotvec(np.outer(np.interp(np.arange(22),[11,21],[0,1]),[0,0,g.get('extra',.2)]))*self.r
 def reach(self,peek=None):
  if np.linalg.norm(self.last-self.p[0])>.07:self.move(0)
  for i in (2,4,6,7,8):
   self.move(i)
  if peek:peek('approach')
  self.move(9,v=.005)
  self.move(10,v=.004,hold=4)
  if peek:peek('pre')
 def lift(self,peek=None):
  self.move(11,1,n=5,hold=7)
  if peek:peek('closed')
  if self.twist:
   for i in (13,15,17,19,21):self.move(i,1,ang=.034)
   self.hold(1,5)
  else:
   for i in [12,13,14,15]:
    self.move(i,1,v=self.cfg.get('vlift',.006))
    if peek:peek(str(i))
  if peek:peek('up')
 def finish(self,peek=None):
  if not self.twist:
   for i in [16,17,18,19,20,21]:self.move(i,1,v=self.cfg.get('carry',.007))
   self.hold(1,4)
  if peek:peek('arrive')
  self.hold(-1,12)
  if self.twist:
   self.go(self.p[-1]+np.array([0.,0.,.125]),self.r[-1])
   self.move(4);self.move(1);self.move(0,hold=4)
  else:
   self.go(self.p[-1]+np.array([0.,0.,.10]),self.r[-1],hold=2)
  if peek:peek('out')
 def execute(self,k,shift=(0.,0.),cfg=None,peek=None):
  self.plan(k,shift,cfg);self.reach(peek);self.lift(peek);self.finish(peek)
  return self.n
def trial(key,params,ids=range(40,45),mode='demo'):
 from world import Trial
 env=Trial(key);k=next(j for j,q in enumerate(paths)if q['sources'][0][0]==key)
 import time
 t=time.time();res=[]
 try:
  for id in ids:
   for tag,g in params.items():
    env.reset(id,mode);env.observe()
    arm=Arm(env.obs,env.step);width={}
    def store(l):
     if l in ['closed','up','arrive']:width[l]=round(float(env.obs()[-1])*1000,2)
    dv=g.get('shift',{}).get(str(id),[0.,0.])
    arm.execute(k,dv,g,store);env.observe()
    s=env.score()
    r=dict(id=id,tag=tag,key=key,shift=dv,width=width,**s);res.append(r)
    print(key,tag,id,s['stable'],s['first'],s['steps'],width,'run',round(time.time()-t,1),flush=True)
 finally:env.close()
 return res
if __name__=='__main__':
 import sys
 for t in sys.argv[1:]:save(R/f'single0_{t}.json',trial(t,{'plain':{}}))
