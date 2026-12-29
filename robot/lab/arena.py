"""LIBERO evaluation harness. No policy imports. No state or reward sent as model input."""
from robot import environment,OffScreenRenderEnv,bddl
import numpy as np,time,h5py,os,json,sys
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
L=Path('lab')
class Arena:
 def __init__(self,source='combo',seed=332):
  self.e=OffScreenRenderEnv(bddl_file_name=str(bddl(source)),use_camera_obs=False,camera_names=['agentview'],camera_heights=128,camera_widths=128,render_gpu_device_id=-1,hard_reset=False)
  self.e.seed(seed);self.e.reset();self.e.env.deterministic_reset=True
  self.sim=self.e.env.sim;self.source=source
  self.pruned=np.load(L/'source/pruned_init.npy')
  self.base=self.sim.model._model.geom_rgba.copy();self.mat0=self.sim.model._model.geom_matid.copy()
 def reset(self,i,pool='official',seed=332,view=0):
  self.e.reset()
  if pool=='official':s=self.pruned[i]
  elif pool=='dev':
   # Single task starts only, never used to fit a complete A->B program.
   task='bowl'if i<5 else 'close'
   with h5py.File('data/'+task+'.hdf5')as f:s=f[f'data/demo_{40+i%5}/states'][0]
  elif pool=='fresh':
   np.random.seed(seed+i)
   self.e.env.deterministic_reset=False
   self.e.reset();self.e.env.deterministic_reset=True
   s=self.e.get_sim_state()
  elif pool=='train':
   with h5py.File('data/'+self.source+'.hdf5')as f:s=f[f'data/demo_{i}/states'][0]
  else:raise ValueError(pool)
  self.o=self.e.set_init_state(s)
  self.frame=0;self.anysuccess=False;self.in_at=None;self.closed_at=None;self.finished_at=None
  self.log=[]
  self.set_view(view)
  return self.obs()
 def set_view(self,view):
  m=self.sim.model._model
  m.geom_rgba[:]=self.base;m.geom_matid[:]=self.mat0
  if view:
   for i in range(m.ngeom):
    name=m.body(m.geom_bodyid[i]).name or ''
    if name in ('world','table','kitchen_table_main','kitchen_table','arena','floor')or 'table' in name:
     m.geom_rgba[i,:3]=[.08,.27,.49]if view==1 else [.55,.17,.08]
     if m.geom(i).name=='table_visual':m.geom_matid[i]=-1
 def obs(self):
  w=self.o['robot0_gripper_qpos']
  return np.r_[self.o['robot0_eef_pos'],self.o['robot0_eef_quat'],w[0]-w[1]]
 def capture(self):
  return self.sim.render(width=128,height=128,camera_name='agentview')[::-1].copy()
 def score(self):
  pred=self.e.env._eval_predicate;site='white_cabinet_1_bottom_region'
  inside=bool(pred(['in','akita_black_bowl_1',site]));closed=bool(pred(['close',site]))
  if inside and self.in_at==None:self.in_at=self.frame
  if closed and self.closed_at==None:self.closed_at=self.frame
  if closed and inside and self.finished_at==None:self.finished_at=self.frame
  return [inside,closed]
 def step(self,u):
  assert len(u)==7 and np.isfinite(u).all()
  self.o,r,d,info=self.e.step(np.clip(u,-1.,1.))
  self.frame+=1
  vals=self.score()
  self.anysuccess|=bool(d)
  self.log.append(vals)
  return self.obs()
 def report(self):
  return dict(frames=self.frame,in_at=self.in_at,closed_at=self.closed_at,finished_at=self.finished_at,ever=self.anysuccess,last=self.score(),stable=bool(len(self.log)>=5 and np.all(self.log[-5:])))
 def close(self):self.e.close()
if __name__=='__main__':
 e=Arena('bowl');m=e.sim.model._model
 print('bodies',[(i,m.body(i).name)for i in range(m.nbody)if not (m.body(i).name or '').startswith('robot')])
 with h5py.File('data/bowl.hdf5')as f:
  for i in [3,3,2]:
   v=e.reset(i,'train');d=f[f'data/demo_{i}']
   a=d['actions'][:]
   s=time.time();Y=[]
   for j,u in enumerate(a):
    v=e.step(u);Y.append(v)
    if j==0:
     img=e.capture()
     print('frame 0',v,'demo',d['obs/ee_pos'][0],Rot.from_rotvec(d['obs/ee_ori'][0]).as_quat())
     e.set_view(1);other=e.capture();print('image RGB diff',abs(img.astype(float)-other).mean());e.set_view(0)
   Y=np.stack(Y)
   print('run',i,time.time()-s,e.report(),np.mean(abs(Y[:,:3]-d['obs/ee_pos'][:])),flush=True)
   t=time.time()
   for j in range(5):e.capture()
   print('render',round((time.time()-t)/5,3))
 e.close()

