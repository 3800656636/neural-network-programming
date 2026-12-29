"""Isolated LIBERO simulator with a score-only oracle. Never imported by the visual policy."""
import sys,os,h5py,numpy as np,yaml,hashlib,time,json
from registry import *
os.environ['MUJOCO_GL']='glfw'
lp=os.environ.get('FS_PLUS','0')=='1'
lib=plus if lp else native
sys.path.insert(0,str(lib.resolve().parents[1]))
cfg=Path('final/asset')/('plus_cfg'if lp else 'native_cfg')
cfg.mkdir(exist_ok=True)
os.environ['LIBERO_CONFIG_PATH']=str(cfg.resolve())
paths={'benchmark_root':lib,'bddl_files':lib/'bddl_files','init_states':lib/'init_files','assets':lib/'assets','datasets':Path('data')}
if not (cfg/'config.yaml').exists():(cfg/'config.yaml').write_text(yaml.safe_dump({k:v.resolve().as_posix()for k,v in paths.items()}))
if lp:
 # Exclude only the optional sensor-noise plugin on this host. All tested tasks have noise=0.
 # Import the upstream wrapper from the pinned checkout, intact from class ControlEnv onward.
 import importlib.abc,importlib.util
 class NoNoise(importlib.abc.MetaPathFinder,importlib.abc.Loader):
  def find_spec(self,fullname,path,target=None):
   if fullname=='libero.libero.envs.env_wrapper':
    return importlib.util.spec_from_file_location(fullname,lib/'envs/env_wrapper.py',loader=self)
  def create_module(self,spec):return None
  def exec_module(self,module):
   f=Path(module.__spec__.origin);src=f.read_text(encoding='utf8')
   cut=src.index('from wand.api');end=src.index('class ControlEnv:')
   src=src[:cut]+'\n'*src[cut:end].count('\n')+src[end:]
   exec(compile(src,str(f),'exec'),module.__dict__)
 sys.meta_path.insert(0,NoNoise())
from libero.libero.envs import OffScreenRenderEnv
from libero.libero import get_libero_path
assert Path(get_libero_path('assets')).resolve()==(lib/'assets').resolve()
names={'cup':'moka_pot_1','pan':'chefmate_8_frypan_1','bowl':'akita_black_bowl_1'}
plus_meta={x['id']:x for f in ('plus','supplement')for x in read(P/(f+'.json'))}
def desc(key,case):
 t=task(lib,key);label=('p'if lp else '')+key
 if case:
  assert lp;v=plus_meta[case];assert key==v['task']
  if v['group']in ['add','layout']:label='p'+str(case)
  if case<10000:t=t.parent/(v['name']+'.bddl')
  elif v['group']=='multi':
   t=t.parent/(plus_meta[v['background']]['name']+'_view_'+plus_meta[v['view']]['name'].split('_view_')[-1]+'.bddl')
 assert '_noise_'not in t.name and '_language_'not in t.name
 return t,label
class Trial:
 def __init__(self,key,case=0,seed=871):
  self.key=key;self.case=case
  self.bddl,self.label=desc(key,case)
  np.random.seed(seed)
  e=self.e=OffScreenRenderEnv(bddl_file_name=self.bddl.resolve().as_posix(),use_camera_obs=False,camera_names=['agentview','robot0_eye_in_hand'],camera_heights=128,camera_widths=128,render_gpu_device_id=-1,hard_reset=False)
  if lp:assert not e.noise
  e.seed(seed);e.reset();e.env.deterministic_reset=True
  self.sim=e.env.sim;self.m=self.sim.model._model
  self.known=np.load(D/'init'/(self.label+'.npy'))
  self.objs=e.env.obj_body_id
  self.goals=e.env.parsed_problem['goal_state']
  if case>=10000:
   from extra import change
   change(self,plus_meta[case],plus_meta)
 def reset(self,i,mode='official'):
  self.e.reset()
  if mode=='official':s=self.known[i]
  elif mode=='demo':
   assert self.key in ['stove','cup','pan','bowl','close'] and not lp
   with h5py.File('data/'+self.key+'.hdf5')as f:s=f[f'data/demo_{i}/states'][0]
  elif mode=='fresh':
   assert not lp and self.key in ['cup','pan','bowl']
   with np.load(D/f'fresh/{self.key}{i}.npz') as f:s=f['state']
  elif mode=='sample':
   assert self.key in ['stove','cup','pan','bowl','close','k4']
   self.e.env.deterministic_reset=False
   self.e.seed(i);np.random.seed(i);self.e.reset();self.e.env.deterministic_reset=True
   s=self.e.get_sim_state()
  else:raise ValueError(mode)
  self.o=self.e.set_init_state(s.copy())
  self.init_hash=hashlib.sha256(s.tobytes()).hexdigest()
  self.n=0;self.ever=False;self.history=[];self.motion=[]
  self.snap=[];self.vid=False
  return self.obs()
 def obs(self):
  o=self.o;w=o['robot0_gripper_qpos']
  return np.r_[o['robot0_eef_pos'],o['robot0_eef_quat'],w[0]-w[1]]
 def rgb(self,cam='agentview',size=128):
  return self.sim.render(width=size,height=size,camera_name=cam)[::-1].copy()
 def step(self,u):
  assert len(u)==7 and np.isfinite(u).all()
  self.o,reward,done,_=self.e.step(np.clip(u,-1.,1.));self.n+=1
  self.ever|=bool(done)
  self.history.append([bool(self.e.env._eval_predicate(state))for state in self.goals])
  if self.vid and self.n%12==0:self.snap.append(self.rgb())
  return self.obs()
 def observe(self,grip=-1,cam='agentview'):
  v=[]
  for j in range(10):
   self.step(np.array([0.,0.,0.,0.,0.,0.,grip]))
   if j%4 in (0,1):v.append(self.rgb(cam))
  return np.asarray(v)
 def score(self):
  h=np.array(self.history)
  first=[int(a.argmax()+1)if a.any()else None for a in h.T]
  stable=bool(len(h)>=5 and h[-5:].all())
  assert self.ever==bool(h.all(axis=1).any()),(self.ever,h[-2:])
  ordered=stable
  if len(self.goals)==2:
   early=next(j for j,k in enumerate(self.goals)if k[0].lower()in ('turnon','in'))
   ordered=stable and first[early]<first[1-early]
  return dict(steps=self.n,goals=self.goals,first=first,ever=self.ever,stable=stable,ordered=ordered,final=h[-1].tolist(),initsha=self.init_hash)
 def close(self):self.e.close()
if __name__=='__main__':
 for key in sys.argv[1:]:
  e=Trial(key);print('loaded',e.bddl,e.goals,len(e.known),flush=True)
  try:
   e.reset(0,'official' if lp else 'demo')
   print(e.obs().round(4),e.observe().mean(),e.score(),flush=True)
   print('finger',[e.m.geom(i).name for i in range(e.m.ngeom)if 'finger'in (e.m.body(e.m.geom_bodyid[i]).name or '')])
  finally:e.close()
