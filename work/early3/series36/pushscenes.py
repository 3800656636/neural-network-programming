# New physical rollouts. Only the evaluator sees the contact flags and future observations.
import os,sys
from pathlib import Path
import time
sys.path[:0]=['../program22','../program22/deps']
from replay import Record
import numpy as np
def scene(e,i,series=0):
 seed=36472410+i+series*50000
 r=np.random.default_rng(seed)
 th=r.uniform(-np.pi,np.pi);axis=np.array([np.cos(th),np.sin(th)])
 center=r.uniform(190,322,2);angle=r.uniform(0,2*np.pi)
 origin=center+np.array([np.sin(angle),-np.cos(angle)])*45
 initial=np.r_[center-r.uniform(125,165)*axis,origin,angle,0.,0.]
 t=int(r.choice([21,24,27,30]))
 theta=th+r.uniform(-.18,.18)+np.repeat(r.normal(0,.18,t//3),3)
 speed=np.r_[np.linspace(.02,r.uniform(.08,.13),18),np.repeat(r.uniform(.15,.28),t-18)]
 a=(speed[:,None]*np.stack([np.cos(theta),np.sin(theta)],1)+r.normal(0,.015,(t,2))).astype('f')
 phase=th+r.uniform(-np.pi,np.pi);mag=r.uniform(.13,.34)
 history=[];outputs=[];motions=[];hits=[];coords=[];ever=[]
 for k in range(4):
  e.reset(seed=seed,options={'state':initial.copy()})
  past=[]
  for j,u in enumerate(a):
   prev,h=e.advance(u);past.append(h)
   if k==0 and t-9<=j+1 and (j+1)%3==0:history.append(e.render())
  if k==0:old=prev.copy();initialHits=any(past)
  assert np.array_equal(old,prev) and initialHits==any(past)
  v=phase+k*np.pi/2
  action=np.tile(mag*np.array([np.cos(v),np.sin(v)],dtype='f'),(6,1))
  motions.append(np.concatenate([a[-9:],action]));future=[];used=[];positions=[]
  for j,u in enumerate(action):
   post,h=e.advance(u);used.append(h);positions.append(post)
   if j in (2,5):future.append(e.render())
  outputs.append(future);coords.append(positions);hits.append(used)
 assert np.array(history).shape==(4,224,224,3)
 return dict(seed=seed,rgb=np.array(history),future=np.array(outputs),pastHit=initialHits,old=old,coords=np.array(coords),hit=np.array(hits),actions=np.array(motions))
def main():
 e=Record();t=time.perf_counter()
 for series,n in [(0,1024),(1,256)]:
  for j in range(0,n,16):
   dest=Path('data/push')/f'{series}_{j:04d}.npz';dest.parent.mkdir(exist_ok=True)
   if dest.exists():continue
   result=[scene(e,i,series)for i in range(j,j+16)]
   batch={k:np.stack([row[k]for row in result])for k in result[0]}
   f=dest.with_suffix('.tmp.npz');np.savez_compressed(f,**batch);os.replace(f,dest)
   print(series,j,batch['hit'][:,:,:3].any(2).mean(),round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':main()

