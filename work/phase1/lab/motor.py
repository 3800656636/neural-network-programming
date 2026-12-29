"""Reusable closed-loop paths synthesized from the two unlabeled demonstration libraries.
Only receives current end-effector pose and aperture. No BDDL state, object pose or reward.
"""
from body import *
def interpolate(p0,rot0,p1,rot1,k):
 r=(rot1*rot0.inv()).as_rotvec()
 for t in np.linspace(1/k,1,k):
  yield p0*(1-t)+p1*t,Rot.from_rotvec(t*r)*rot0
def execute(sense,step,policy,shift=None,config=None):
 g={}if config is None else config
 H=np.array(policy['mean'])
 rot=Rot.from_rotvec(H[:,3:6]);p=H[:,:3].copy()
 u=sense();last=u[:3];turn=Rot.from_quat(u[3:7])
 tick=[];anchors=[]
 def go(pt,R,grip,n=0,hold=0,speed=.006):
  nonlocal last,turn
  if not n:
   n=max(3,int(np.ceil(max(np.linalg.norm(pt-last)/speed,(R*turn.inv()).magnitude()/.046))))
  for q,r in [*interpolate(last,turn,pt,R,n)]+[(pt,R)]*hold:
   o=sense()
   dp=q-o[:3];dr=(r*Rot.from_quat(o[3:7]).inv()).as_rotvec()
   a=np.r_[dp*g.get('kp',38.),dr*g.get('kr',3.8),grip]
   a[:6]=np.clip(a[:6],-.85,.85)
   y=step(a);tick.append(y.copy())
  last=pt;turn=R
 def waypoint(i,grip=-1,**kw):
  go(p[i],rot[i],grip,**kw)
  anchors.append([i,len(tick),*np.round(sense(),5)])
 if policy['toggle']:
  off=np.zeros(3);off[:2]=np.zeros(2)if shift is None else shift
  off+=np.array(g.get('grasp',[0,0,0]))
  p[:,0:3]+=np.outer(np.interp(np.arange(len(p)),[0,6,13,17],[0.,1.,1.,0.]),off)
  for j in [3,5,7,8,9]:waypoint(j)
  waypoint(10,hold=4,speed=.0035)
  waypoint(11,grip=1,n=5,hold=7)
  # Hold the closing pose until the fingers have settled.
  for j in [13,14,15,16,17,18,19,20,21]:
   if j>=18:p[j]+=np.array(g.get('drop',[0.,0.,0.]))*(j-17)/4.
   waypoint(j,grip=1,speed=.0055)
  width=float(np.median(np.asarray(tick)[-16:,-1]))
  waypoint(21,n=1,hold=12)
  # Retract to a position from the demonstration above the work area.
  go(p[17],rot[17],-1,hold=3)
  go(p[5]-off,rot[5],-1,hold=2)
 else:
  if np.linalg.norm(last-p[0])>.08:go(p[1],rot[1],-1)
  for j in [3,5,7,9,11,13,15,17,19,20]:
   if j>=9:p[j]+=np.array(g.get('push',[0.,0.,0.]))*min((j-8)/4,1.)
   waypoint(j,speed=.006 if j<12 else .0045)
  go(p[-1],rot[-1],-1,n=1,hold=8)
  width=float(sense()[-1])
 return dict(length=len(tick),width=width,anchors=anchors)

