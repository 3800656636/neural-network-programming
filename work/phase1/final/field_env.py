"""Use the same fixed physics and task calls as bridge_sim. Only the post-lift camera changes."""
import bridge_sim as b
from field_cards import *
import numpy as np
class WristCamera(b.Camera):
 def observe(self,count=10,grip=1,witness=None):
  rgb=[]
  for j in range(count):
   self.ctx.step(np.r_[np.zeros(6),grip])
   if witness:witness.measure()
   if j%4 in (0,1):rgb.append(self.ctx.rgb(cam='robot0_eye_in_hand'))
  return np.asarray(rgb)
def definitions():
 return [dict(x,fit=read(P/'field_plan.json')['fit'])for x in cards()]
if __name__=='__main__':
 b.Camera=WristCamera
 b.checkplan=definitions
 b.serve(Path(sys.argv[1]))

