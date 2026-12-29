"""Mechanical part. MuJoCo two-way physical contacts at a common spherical tool.
Models use the exact Menagerie joint, rigid body inertial and actuator parameters."""
from pathlib import Path
import sys,xml.etree.ElementTree as ET
sys.path.insert(0,'field/physics')
import mujoco as mj
import numpy as np
path=Path('field')
center=np.array([.466,0.,.354])
def xyz(u):
 a=np.broadcast_to(center,(*u.shape[:-1],3)).copy()
 a[...,:2]+=(u-256.)*.001
 return a
def build(key):
 tree=ET.parse(path/(key+'.xml'))
 r=tree.getroot()
 for node in list(r.iter()):
  for v in list(node):
   if v.tag in ('light','geom','camera','asset','keyframe','contact','exclude','material'):node.remove(v)
 w=r.find('worldbody');r.find('option').set('timestep','.002')
 for v in w.iter('body'):v.set('gravcomp','1')
 tool=next(v for v in w.iter('site') if v.get('name')=='attachment_site')
 parent=next(v for v in w.iter('body')if tool in list(v))
 ET.SubElement(parent,'geom',dict(name='tool',type='sphere',pos=tool.get('pos','0 0 0'),size='.015',mass='0',friction='0 0 0',condim='1',solref='.004 1'))
 block=ET.SubElement(w,'body',name='object',pos='0 0 .354')
 for k,ax,typ,c in [('x','1 0 0','slide','20'),('y','0 1 0','slide','20'),('yaw','0 0 1','hinge','.06')]:
  ET.SubElement(block,'joint',name=k,axis=ax,type=typ,damping=c)
 ET.SubElement(block,'inertial',mass='.2',pos='0 .045 0',diaginertia='.0004 .0003 .0006')
 for size,loc in [('.06 .015 .022','0 .015 0'),('.015 .045 .022','0 .075 0')]:
  ET.SubElement(block,'geom',type='box',size=size,pos=loc,condim='1',friction='0 0 0',solref='.004 1')
 t=ET.tostring(r,encoding='unicode')
 model=mj.MjModel.from_xml_string(t)
 return model
class Robot:
 def __init__(self,key):
  self.m=m=build(key);self.d=mj.MjData(m);self.id=m.site('attachment_site').id
  assert m.nu==7 and m.nq==10
  self.qhome=np.array([0,0,0,-1.57,0,1.57,-.78] if 'panda'in key else [0,.35,0,-1.72,0,1.42,0])
  self.clip=m.jnt_range[:7].T
  self.neutral=self.solve(center,self.qhome)
 def fk(self,q):
  self.d.qpos[:7]=q
  mj.mj_fwdPosition(self.m,self.d)
  return self.d.site_xpos[self.id].copy()
 def solve(self,point,q0):
  q=q0.copy();J=np.zeros((3,self.m.nv))
  for _ in range(35):
   v=point-self.fk(q)
   if np.linalg.norm(v)<1.e-7:return q
   mj.mj_jacSite(self.m,self.d,J,None,self.id)
   H=J[:,:7];delta=H.T@np.linalg.solve(H@H.T+.00008*np.eye(3),v)
   q=np.clip(q+delta/max(1,np.linalg.norm(delta)/.15),self.clip[0]+.002,self.clip[1]-.002)
  if np.linalg.norm(point-self.fk(q))>.00005:raise RuntimeError((point,q,self.fk(q)))
  return q
 def reset(self,q,s=None):
  m=self.m;d=self.d;mj.mj_resetData(m,d)
  d.qpos[:7]=q;d.ctrl[:]=q
  d.qpos[7:]=[2,2,0]if s is None else [*xyz(s[2:4])[:2],s[4]]
  mj.mj_forward(m,d)
  assert d.ncon==0
 def program(self,q,s,signals,nstep=10):
  self.reset(q,s);m,d=self.m,self.d
  traj=[];contacts=0
  for cmd in signals:
   d.ctrl[:]=np.clip(cmd,*m.actuator_ctrlrange.T)
   mj.mj_step(m,d,nstep=nstep)
   mj.mj_fwdPosition(m,d)
   contacts+=int(d.ncon>0)
   traj.append(np.r_[d.site_xpos[self.id],d.qpos[7:]])
  tr=np.stack(traj);assert np.isfinite(tr).all()
  return tr,contacts
 def probes(self):
  v=[]
  for j in range(7):
   vals=[]
   for sign in [-1,1]:
    q=self.neutral
    self.reset(q)
    self.d.ctrl[:]=q+sign*np.eye(7)[j]*.02
    mj.mj_step(self.m,self.d,nstep=350)
    vals.append(self.d.site_xpos[self.id].copy())
   v.append((vals[1]-vals[0])/.04)
  return np.array(v)
if __name__=='__main__':
 for key in ['panda_nohand','iiwa14']:
  a=Robot(key);print(key,a.neutral,a.fk(a.neutral),a.m.body_mass.round(3),a.probes().round(3))
  for xy in [[85,85],[415,85],[415,415],[85,415]]:
   u=xyz(np.array(xy));q=a.solve(u,a.neutral);print(xy,a.fk(q).round(5))


