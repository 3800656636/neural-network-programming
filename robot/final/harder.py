"""Two independent challenges. No held labels used during simulation/conditioning."""
from probegrip import *
def collect_challenge(obj,split,base,num):
 e=Trial(obj);dest=D/'grip'/split;dest.mkdir(exist_ok=True,parents=True)
 audit=R/'protected'/split;audit.mkdir(exist_ok=True,parents=True)
 # Mechanical limits constrain both finger joints symmetrically during the full approach.
 m=e.m
 finger=[j for j in range(m.njnt) if 'finger_joint'in (m.joint(j).name or '')]
 assert len(finger)==2
 orient=np.sign(m.jnt_range[finger].mean(1));assert set(orient)=={-1,1}
 t=time.time()
 try:
  for k in range(num):
   i=base+k;rng=np.random.default_rng(i+5017)
   rad=rng.uniform(.036,.077);angle=rng.uniform(-np.pi,np.pi)
   lim=[.0085,.0115,.0145][k%3] if split=='stop' else 0.
   for q,s in zip(finger,orient):m.jnt_range[q,int(s<0)]=s*lim
   for j in (0,1):
    fname=f'{obj}_{i:05d}_{j}'
    if (dest/(fname+'.npz')).exists():continue
    off=np.array([np.cos(angle),np.sin(angle)])*rad*j
    obs,r=record(e,obj,i,off,'sample')
    save(audit/(fname+'.json'),dict(ep=i,trial=j,shift=off.tolist(),minimum=lim,**r))
    np.savez_compressed(dest/(fname+'.npz'),**obs)
   if k%5==0:print(split,k,round(time.time()-t,1),flush=True)
 finally:e.close()
if __name__=='__main__':
 if sys.argv[1]=='stop':collect_challenge('cup','stop',63910,48)
 elif sys.argv[1]=='pan':collect_challenge('pan','new',64910,60)
