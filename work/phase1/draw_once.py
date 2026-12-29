"""Canonicalize paired rendering within one and only one Trial.
Never feed physics data to an actor. Reuse the first unmodified camera frame iff
source init, timestep, geometry, lighting, camera, joint state and velocity agree exactly.
"""
import collections
def install(world):
 raw=world.Trial.rgb
 def rgb(self,cam='agentview',size=128):
  if not world.lp or not hasattr(self,'init_hash'):return raw(self,cam,size)
  cache=self.__dict__.setdefault('_pair_frames',collections.OrderedDict())
  d=self.sim.data._data
  state=(self.init_hash,self.n,cam,size,d.time,*(getattr(d,name).tobytes()for name in ('qpos','qvel','geom_xpos','geom_xmat','cam_xpos','cam_xmat','light_xpos','light_xdir')))
  if state in cache:return cache[state].copy()
  frame=raw(self,cam,size)
  cache[state]=frame.copy()
  if len(cache)>320:cache.popitem(last=False)
  return frame
 world.Trial.rgb=rgb
