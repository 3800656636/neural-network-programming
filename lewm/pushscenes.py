import os,numpy as np
os.environ.update(SDL_VIDEODRIVER='dummy',PYGAME_HIDE_SUPPORT_PROMPT='1')

from stable_worldmodel.envs.pusht.env import PushT
class Record(PushT):
 def _handle_collision(self,arbiter,space,data):
  super()._handle_collision(arbiter,space,data)
  if {a.body for a in arbiter.shapes}=={self.agent,self.block}:self.hit=True
 def advance(self,a):
  self.hit=False;self.step(a.astype(float));return self._get_obs(),self.hit
