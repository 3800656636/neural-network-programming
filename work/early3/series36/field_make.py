from le_scene import *
import pygame,hashlib
from stable_worldmodel.envs.pusht import env as engine
root=Path('field/task');root.mkdir(exist_ok=True,parents=True)
base=engine.DrawOptions
panel=None
def options(canvas):
 if panel is not None:canvas.blit(panel,(0,0))
 return base(canvas)
engine.DrawOptions=options
def mats():
 y,x=np.mgrid[:512,:512]
 checker=((x//36+y//36)%2)[...,None]
 grain=32*np.sin(.087*x+2*np.sin(.01*y)+np.sin(.045*y))+9*np.sin(.5*x+.005*y)+4*np.sin(.09*y)
 tiles={'white':None,'dark':[35,46,60],'warm':[235,192,121],
  'checks':np.array([53,78,83])+checker*np.array([119,117,112]),
  'wood':np.clip(np.array([157,107,69])+grain[...,None]*[1,.85,.56],0,255)}
 return {k:None if v is None else pygame.surfarray.make_surface(np.broadcast_to(np.array(v,dtype=np.uint8),(512,512,3)).transpose(1,0,2))for k,v in tiles.items()}
def main():
 global panel
 e=Record();m=mats()
 for j,(name,p)in enumerate(m.items()):
  panel=p
  # Independent unpaired calibration stream. Distributed around the working area.
  a=[]
  for i in range(16):
   r=np.random.default_rng(71320309+100*j+i)
   s=np.r_[r.uniform(45,460,2),r.uniform(126,385,2),r.uniform(0,6.28),0.,0.]
   while np.linalg.norm(s[:2]-s[2:4])<147:s[:2]=r.uniform(45,460,2)
   start(e,9511081+100*j+i,s)
   a.append(e.render())
  np.savez_compressed(root/(name+'_cal.npz'),rgb=np.array(a))
 t0=time.time()
 for k in range(0,128,8):
  data=[];imgs={name:[]for name in m}
  for i in range(k,k+8):
   panel=None;seed,s,init,cmd,witness=placement(e,820000+i)
   assert not ((cmd[:,None]==witness[None]).all((-1,-2))).any()
   frames={name:[]for name in m};ys=[]
   start(e,seed,s)
   for a in [None,*witness]:
    if a is not None:ys.append(rollout(e,seed,s,a))
    for name,panel in m.items():frames[name].append(e.render().copy())
   assert np.array_equal(frames['white'][0],init)
   for name in m:imgs[name].append(frames[name])
   panel=None
   end=np.array([rollout(e,seed,s,c)for c in cmd])
   data.append(dict(seed=seed,s=s,witness=witness,y=ys,end=end,cmd=cmd))
  for name in m:np.savez_compressed(root/f'{name}_{k}.npz',rgb=np.array(imgs[name]))
  np.save(root/f'controls_{k}.npy',np.stack([p['cmd']for p in data]))
  np.savez_compressed(root/f'score_{k}.npz',**{name:np.stack([p[name]for p in data])for name in data[0] if name!='cmd'})
  print(k+8,round(time.time()-t0,2),flush=True)
if __name__=='__main__':main()
