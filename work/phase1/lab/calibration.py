"""Unpaired calibration images from extra training-scene resets. No held-out task images. No state coordinates saved."""
from arena import *
from PIL import Image
def sample(e,pool,indices,seed,views,name):
 frames=[];poses=[];start=time.time()
 for i in indices:
  e.reset(i,pool,seed)
  im=[]
  for j in range(10):
   e.step(np.array([0.,0.,0.,0.,0.,0.,-1.]))
   if j%4 in (0,1):
    temp=[]
    for v in views:e.set_view(v);temp.append(e.capture())
    im.append(np.stack(temp))
  frames.append(np.stack(im,1));poses.append(e.obs())
 f=np.stack(frames);np.savez_compressed(L/'source'/f'{name}.npz',images=f,poses=np.stack(poses),indices=indices,views=views,seed=seed)
 print(name,f.shape,'secs',time.time()-start,'change',abs(f[:,0].astype(float)-f[:,-1]).mean(),flush=True)
 if len(views)>1:Image.fromarray(np.hstack(f[0,:,-1])).save(L/'record'/f'{name}_sample.png')
if __name__=='__main__':
 e=Arena('bowl')
 try:
  sample(e,'dev',list(range(10)),332,[0,1,2],'dev_cam')
  for v in [0,1,2]:sample(e,'fresh',list(range(24)),7560+v*100,[v],f'adapt{v}')
 finally:e.close()

