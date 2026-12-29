"""Strict simulator boundary for the additional LIVING_ROOM_SCENE1 task.
The actor can only read external command history and one wrist camera tube at the approach.
Human motor convention: two diagonal release sites around the mean demonstration drop.
"""
import numpy as np,traceback,sys,json,random,time
from pathlib import Path
from world import Trial,OffScreenRenderEnv,lp
from arm import Arm,Rot
from basket_files import BD,BK,bddl,bodies,M,read
class Table(Trial):
 def __init__(self,key):
  assert not lp
  self.key=key;self.case=0;self.bddl=bddl(key)
  np.random.seed(490)
  e=self.e=OffScreenRenderEnv(bddl_file_name=self.bddl.resolve().as_posix(),use_camera_obs=False,
       camera_names=['agentview','robot0_eye_in_hand'],camera_heights=128,camera_widths=128,render_gpu_device_id=-1,hard_reset=False)
  e.seed(490);e.reset();e.env.deterministic_reset=True
  self.sim=e.env.sim;self.m=self.sim.model._model
  if key=='pair':self.known=np.load(BD/'pair_official.npy')
  else:
   with np.load(BD/(key+'_motor.npz'))as f:self.known=f['state']
  self.objs=e.env.obj_body_id;self.goals=e.env.parsed_problem['goal_state']
  assert all(g[0].lower()=='in' and g[2]=='basket_1_contain_region' for g in self.goals)
  self.allgoals=[[self.goals[0][0],obj,'basket_1_contain_region']for obj in bodies]
 def start(self,i,fresh=False,record=False):
  if fresh:
   assert self.key=='pair'
   old=self.known
   self.e.env.deterministic_reset=False
   np.random.seed(i);random.seed(i);self.e.seed(i)
   self.e.reset()
   self.e.env.deterministic_reset=True
   self.known=np.asarray([self.e.get_sim_state()])
   self.reset(0);self.known=old
  else:self.reset(i)
  self.vid=record;self.all_history=[];self.gap=[]
 def step(self,u):
  x=super().step(u)
  self.all_history.append([bool(self.e.env._eval_predicate(g))for g in self.allgoals])
  return x
 def audit(self):
  r=self.score()
  h=np.array(self.all_history,dtype=bool)
  order=[int(np.argmax(q)+1)if q.any()else None for q in h.T]
  assert len(h)>=5
  return dict(**r,intervals=[[int(i)for i in np.flatnonzero(np.diff(np.r_[False,u,False].astype(np.int8)))+1]for u in h.T],all_first=order,all_stable=h[-5:].all(0).tolist(),all_final=h[-1].tolist(),grasp=self.gap)
def plans():
 return np.array(read(M/'basket_templates.json')['paths'])
def near(e,k):
 a=Arm(e.obs,e.step)
 a.k=k
 y=plans()[k]
 a.grasp=y[11,:3].copy();a.grasp[2]=y[10,2]
 a.pose=Rot.from_rotvec(y[11,3:6])
 a.home=y[0,:3];a.neutral=Rot.from_rotvec(y[0,3:6])
 if np.linalg.norm(a.home-a.last)>.065:a.go(a.home,a.neutral)
 a.go(y[4,:3],Rot.from_rotvec(y[4,3:6]))
 a.go(a.grasp+[0,0,.145],a.pose,hold=6)
 frames=[]
 for j in range(2):
  e.step(np.r_[np.zeros(6),-1])
  frames.append(e.rgb(cam='robot0_eye_in_hand'))
 return a,np.stack(frames)
def carry(e,a,shift,stage,parameters):
 k=a.k;config=parameters.get(str(k),{})
 y=plans()[k]
 off=np.r_[shift,0.]+np.array(config.get('offset',[0.,0.,0.]))
 goal=a.grasp+off
 a.go(goal+[0,0,.042],a.pose,v=.008)
 a.go(goal,a.pose,v=.0038,hold=5)
 a.hold(1,13)
 # Gripper widths are audit data and never enter the decision.
 width=float(e.obs()[-1])
 high=float(max(y[13:,2].max(),y[-1,2]+.05))
 a.go(np.array([*goal[:2],high]),a.pose,1,v=.0065,hold=3)
 rise=float(e.obs()[-1])
 dest=y[-1,:3].copy()
 dest[:2]=plans()[:,-1,:2].mean(0)
 rot=Rot.from_rotvec(y[-1,3:6])
 target=np.array(config.get('slot',[.028,.023]))
 dest[:2]+=target*(1 if stage==0 else -1)
 dest+=np.array(config.get('release',[0.,0.,0.]))
 a.go(np.array([*dest[:2],high]),rot,1,v=.008,hold=3)
 a.go(dest,rot,1,v=.005,hold=5)
 gap=float(e.obs()[-1]);a.hold(-1,14)
 a.go(np.array([*dest[:2],high+.045]),rot,-1,v=.009)
 if stage==0:a.go(a.home,a.neutral,-1,v=.010,hold=3)
 e.gap.append(dict(command=k,width=width,rise=rise,arrival=gap,stage=stage,steps=e.n))
def serve(root):
 env=None;previous=None
 def emit(q):print('@@'+json.dumps(q,default=lambda x:x.tolist()),flush=True)
 def snap(x):np.save(root/'ob.npy',x);emit({})
 try:
  for line in sys.stdin:
   try:
    q=json.loads(line);op=q['op']
    if op in ('reset','cal'):
     key=q['key']
     if previous!=key:
      if env is not None:env.close();env=None
      previous=None;env=Table(key);previous=key
     if op=='cal':
      assert key in BK
      wrist=[]
      for i in range(45):
       env.start(i);env.observe()
       a,view=near(env,BK.index(key));wrist.append(view)
      snap(np.stack(wrist))
     else:
      if key!='pair':assert 40<=q['index']<50
      env.start(q['index'],q['fresh'],q.get('video',False));snap(env.observe())
    elif op=='near':
     a,v=near(env,q['command']);snap(v)
    elif op=='carry':
     carry(env,a,q['shift'],q['stage'],q['parameters'])
     snap(env.observe())
    elif op=='end':
     if env.vid:np.save(root/'replay.npy',np.stack([*env.snap,env.rgb()]))
     emit(env.audit())
    else:raise ValueError(op)
   except BaseException:
    emit(dict(error=traceback.format_exc()))
    if env is not None:env.close();env=None
    previous=None
 finally:
  if env is not None:env.close()
if __name__=='__main__':serve(Path(sys.argv[1]))
