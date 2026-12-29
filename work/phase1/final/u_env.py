"""Dedicated wrist observation includes two extra open-hand frames before lift."""
from field_env import WristCamera,b
from u_cards import cards
import numpy as np,sys
from pathlib import Path
def lift(a,key,shift):
 assert key=='cup'
 a.plan(0,shift);a.reach()
 e=a.step.__self__
 pre=[]
 for _ in range(2):
  e.step(np.r_[np.zeros(6),-1]);pre.append(e.rgb(cam='robot0_eye_in_hand'))
 e.u_pre=np.stack(pre)
 a.lift()
 a.plan(0,(0.,0.));a.move(15,1,hold=5)
class History(WristCamera):
 def observe(self,count=10,grip=1,witness=None):
  rgb=super().observe(count,grip,witness)
  return np.concatenate((self.ctx.u_pre,rgb[-6:]))
def calibration(e,plan):
 assert not plan['case'];examples=[]
 for index,seed in enumerate(plan['fit']):
  b.spawn(e,seed);e.observe()
  a=b.Arm(e.obs,e.step)
  lift(a,'cup',b.disturbance(seed,index%2,True))
  obs=History(e);x=obs.observe()
  for j in range(4):e.step(np.array([0.,.32,0.,0.,0.,0.,1.]))
  release=obs.observe(14,-1)
  examples.append([x,release])
 rng=np.random.default_rng(91322)
 return np.stack(examples)[rng.permutation(len(examples))]
if __name__=='__main__':
 b.checkplan=cards
 b.Camera=History;b.attempt=lift;b.calibrate=calibration
 b.serve(Path(sys.argv[1]))
