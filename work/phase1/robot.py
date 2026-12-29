import os,sys
from pathlib import Path
os.environ['MUJOCO_GL']='glfw'
here=Path(__file__).resolve().parent
lib=here/'LIBERO-master/libero/libero'
sys.path.insert(0,str(here/'LIBERO-master'))
cfg=here/'sim_cfg'
cfg.mkdir(exist_ok=True)
os.environ['LIBERO_CONFIG_PATH']=str(cfg)
import numpy as np, yaml,h5py
paths={'benchmark_root':lib,'bddl_files':lib/'bddl_files','init_states':lib/'init_files','assets':lib/'assets','datasets':here/'data'}
(cfg/'config.yaml').write_text(yaml.safe_dump({k:v.as_posix() for k,v in paths.items()}))
from libero.libero.envs import OffScreenRenderEnv
def bddl(task):
 import json
 name={'close':'KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet','bowl':'KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet','combo':'KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it'}[task]
 return lib/'bddl_files'/('libero_10'if task=='combo'else 'libero_90')/(name+'.bddl')
def environment(task):
 env=OffScreenRenderEnv(bddl_file_name=str(bddl(task)),camera_heights=128,camera_widths=128,camera_names=['agentview'],render_gpu_device_id=-1)
 env.seed(732);env.reset()
 return env
if __name__=='__main__':
 env=environment('close')
 try:
  with h5py.File(here/'data/close.hdf5','r')as f:
   a=f['data/demo_45']
   o=env.set_init_state(a['states'][0]);img=o['agentview_image']
   print('obs',img.shape,img.mean(),abs(img.astype(float)-a['obs/agentview_rgb'][0]).mean())
   for u in a['actions'][:]:
    obs,reward,done,info=env.step(u)
    if done:break
   print('demo',done,reward)
 finally:env.close()

