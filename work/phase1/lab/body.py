"""Motor observation and actuator tracking. The policy can only use robot proprioception. No object state."""
from pathlib import Path
import numpy as np,json
from scipy.spatial.transform import Rotation as Rot
L=Path('lab');M=L/'memory';D=L/'source/blind'
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def seq(i,split='fit'):return np.load(D/f'{split}{i}.npz')
def event(idx,split='fit'):
 with seq(idx,split)as f:
  u=f['u'];p=f['pos'];ori=f['ori'];gr=f['grip'];width=gr[:,0]-gr[:,1]
 v=u[:,-1]>0;seg=np.flatnonzero(np.diff(np.r_[False,v,False])).reshape(-1,2)
 if not len(seg):return None
 b,e=max(seg,key=lambda x:x[1]-x[0]);q=min(e-1,b+7)
 return dict(t=b,stop=e,dt=e-b,id=idx,p=p[q],ori=ori[q],width=width[q],p0=p[b],r0=ori[b],peak=p[b:e,2].max(),release=p[e-1],changes=len(seg))
def grasp_set(key='A'):
 d=read(M/f'align_{key}.json')
 ids=[j for j,z in enumerate(d['fit']['ids'])if d['proposals'][z]=='移放']
 ans=[event(i)for i in ids];return [a for a in ans if a is not None]
if __name__=='__main__':
 a=grasp_set()
 for r in a:
  print(r['id'],r['t'],r['dt'],r['changes'],np.round(r['p'],3),round(r['width'],3),np.round(Rot.from_rotvec(r['ori']).as_euler('xyz'),2),np.round(r['release'],3))

