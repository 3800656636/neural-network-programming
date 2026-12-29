from pathlib import Path
import h5py,numpy as np,json,sys
from scipy.spatial.transform import Rotation as Rot
D=Path('final/data');M=Path('final/model');R=Path('final/record')
def getep(t,i):
 with h5py.File('data/'+t+'.hdf5')as f:
  demo=f['data/demo_'+str(i)]
  o=demo['obs'];p=o['ee_pos'][:];r=o['ee_ori'][:]
  w=o['gripper_states'][:];a=demo['actions'][:]
 return np.c_[p,r,w[:,0]-w[:,1],a[:,-1]],a
def changes(H):
 v=H[:,7]>0
 pairs=np.flatnonzero(np.diff(np.r_[False,v,False])).reshape(-1,2)
 return [(int(b),int(e))for b,e in pairs]
def stats(t):
 trajectories=[getep(t,i)[0]for i in range(40)]
 for j,x in enumerate(trajectories[:12]):
  c=changes(x)
  print(t,j,len(x),c,'min effector',x[x[:,2].argmin(),:3].round(3),'end',x[-1,:3].round(3))
 for j in [0,4]:
  x=trajectories[j]
  y=np.c_[x[:,:3],Rot.from_rotvec(x[:,3:6]).as_euler('xyz'),x[:,6:]]
  print('\n'.join(str(k)+' '+' '.join(str(q)for q in y[k].round(3))for k in range(0,len(x),7)))
if __name__=='__main__':
 for k in sys.argv[1:]:stats(k)
