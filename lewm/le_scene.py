"""Physical data for a single factor-composition experiment. Run under Python 3.13.
The planner receives observed images and the raw candidate actions only.
"""
from pushscenes import Record
import numpy as np
from pathlib import Path
import os, time
out=Path('data/lewm')
out.mkdir(exist_ok=True,parents=True)
def save(name,**kw):
 p=out/(name+'.npz');t=p.with_suffix('.tmp.npz')
 np.savez_compressed(t,**kw);os.replace(t,p)
def start(e,seed,s,slow=True):
 e.reset(seed=int(seed),options=dict(state=s.copy(),goal_state=np.array([95.,95.,300.,220.,0.,0.,0.])))
 e.k_p,e.k_v=(32.,12.) if slow else (100.,20.)
 assert np.allclose(e._get_obs()[:4],s[:4],atol=1e-7)
def measure(e):
 rng=np.random.default_rng(910443)
 u=rng.uniform(-.42,.42,(2,16,5,2));traj=np.empty_like(u)
 for typ in [0,1]:
  for j in range(16):
   s=np.array([155.,185.,375.,320.,0.,0.,0.])
   start(e,938100+typ*16+j,s,typ==1)
   last=s[:2].copy()
   for t,a in enumerate(u[typ,j]):
    state,hit=e.advance(a);assert not hit
    traj[typ,j,t]=state[:2]-last;last=state[:2].copy()
 save('sensors',u=u,step=traj)
def unit(a):
 return np.stack([np.cos(a),np.sin(a)],-1)
def placement(e,i):
 seed=82374200+i
 r=np.random.default_rng(seed)
 a=r.uniform(0,2*np.pi);angle=r.uniform(0,2*np.pi);center=r.uniform(215,297,2)
 origin=center+45*np.array([np.sin(angle),-np.cos(angle)])
 s=np.r_[center-148*unit(a),origin,angle,0.,0.]
 start(e,seed,s)
 gap=r.uniform(4.,18.)
 def clear(d):
  p=tuple(center-d*unit(a))
  return min(sh.point_query(p).distance for sh in e.block.shapes)-15.
 ds=np.arange(145.,-1.,-1.);j=next(k for k,d in enumerate(ds)if clear(d)<gap)
 s[:2]=center-ds[j-1]*unit(a)
 start(e,seed,s)
 assert clear(ds[j-1])>=gap-1e-5
 init=e.render().copy()
 for _ in range(10):
  state,hit=e.advance(np.zeros(2))
  assert not hit and np.allclose(state,s)
 assert np.array_equal(e.render(),init)
 # Shared candidate set covers all four headings equally, with independently shuffled indices.
 theta=a+r.uniform(-.04,.04)
 cmds=[amp*unit(theta+k*np.pi/2+eps)for k in range(4)for eps in (-.28,0.,.28)for amp in (.12,.25,.40,.56)]
 raw=np.tile(np.array(cmds,dtype='f')[r.permutation(len(cmds)),None],(1,5,1))
 goals=[amp*unit(a-np.pi/2+r.uniform(-.23,.23)) for amp in r.uniform([.145,.265,.43],[.215,.37,.545])]
 wanted=np.tile(np.array(goals,dtype='f')[r.permutation(3),None],(1,5,1))
 return seed,s,init,raw,wanted
def rollout(e,seed,s,cmd):
 start(e,seed,s)
 for u in cmd:
  state,_=e.advance(np.array([-u[1],u[0]],float))
 return state.copy()
def generate(e,i):
 seed,s,init,raw,wanted=placement(e,i)
 frames=[];targets=[];repark=[]
 for cmd in wanted:
  y=rollout(e,seed,s,cmd);targets.append(y);frames.append(e.render().copy())
  alt=y.copy();alt[:2]=s[:2];alt[-2:]=0.
  start(e,seed,alt)
  assert np.allclose(e._get_obs()[2:5],y[2:5],atol=1e-5)
  repark.append(e.render().copy())
 ends=np.array([rollout(e,seed,s,cmd)for cmd in raw])
 return dict(rgb=np.array([init,*frames,*repark]),actions=raw),dict(seed=seed,s=s,y=np.array(targets),end=ends,witness=wanted)
def main():
 e=Record();measure(e)
 t0=time.time()
 for k in range(0,256,8):
  if (out/f'obs{k:03d}.npz').exists()and(out/f'grade{k:03d}.npz').exists():continue
  rows=[generate(e,i)for i in range(k,k+8)]
  for j,name in enumerate(['obs','grade']):
   fields=rows[0][j].keys()
   save(name+f'{k:03d}',**{key:np.stack([o[j][key]for o in rows])for key in fields})
  print(k+8,round(time.time()-t0,1),flush=True)
if __name__=='__main__':main()

