"""Simulator child process. Only accepts reset ID and low-level actions. No access to commands."""
from robot import *
import json
path=Path(sys.argv[1])
def send(frames,o,done):
 np.save(path,np.stack(frames))
 print('@@'+json.dumps([o['robot0_eef_pos'].tolist(),bool(done)]),flush=True)
def play(ee,actions):
 frames=[];success=False
 for act in actions:
  o,r,done,_=ee.step(np.array(act,dtype=float))
  frames.append(o['agentview_image'][::-1].copy());success|=bool(done)
 return frames,o,success
env=environment('combo')
env.env.deterministic_reset=True
env.env.hard_reset=False
try:
 with h5py.File(here/'data/combo.hdf5') as f:
  for line in sys.stdin:
   msg=json.loads(line)
   if 'reset'in msg:
    env.reset()
    env.set_init_state(f['data/demo_'+str(msg['reset'])+'/states'][0])
    frames,o,done=play(env,[[0,0,0,0,0,0,-1]]*10)
    send([frames[j]for j in [0,1,4,5,8,9]],o,done)
   else:
    frames,o,done=play(env,msg['actions'])
    send(frames[-2:],o,done)
finally:env.close()

