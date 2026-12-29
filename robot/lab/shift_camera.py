"""Counterfactual camera pose in MuJoCo. No changes to pixel arrays or object dynamics.
The model never receives the pose or shift. Training and test use disjoint random reset seeds.
"""
from arena import Arena
from pathlib import Path
import numpy as np,sys
import runtime_mix
class ShiftedArena(Arena):
 def __init__(self,*a,**kw):
  super().__init__(*a,**kw)
  m=self.sim.model._model;self.cid=m.camera('agentview').id
  assert m.cam_bodyid[self.cid]==0
  self.cam0=m.cam_pos[self.cid].copy()
 def set_view(self,view):
  assert view in (0,3)
  super().set_view(0)
  self.sim.model._model.cam_pos[self.cid]=self.cam0+(np.array([0.,.085,0.])if view==3 else 0.)
  self.sim.forward()
def sample():
 e=ShiftedArena('bowl')
 try:
  images=[]
  for i in range(24):
   e.reset(i,'fresh',seed=54239,view=3);frames=[]
   for j in range(10):
    e.step(np.array([0.,0.,0.,0.,0.,0.,-1.]))
    if j%4 in [0,1]:frames.append(e.capture())
   images.append(frames)
  # No poses, pairing labels, state or reward in the calibration file.
  np.savez_compressed('lab/source/camera_shift.npz',images=np.asarray(images))
  print('Collected independent resets',np.shape(images))
 finally:e.close()
if __name__=='__main__':
 if sys.argv[1]=='sample':sample()
 else:
  runtime_mix.Arena=ShiftedArena
  runtime_mix.run(Path(sys.argv[1]),sys.argv[2])
