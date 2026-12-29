import numpy as np, h5py
from scipy.spatial.transform import Rotation
np.set_printoptions(precision=3,suppress=True)
for task in ['bowl','close']:
 print(task)
 with h5py.File(f'data/{task}.hdf5')as f:
  for i in [0,1,2,3,4,5,6,7,8,9]:
   t=f[f'data/demo_{i}'];a=t['actions'][:];x=t['obs/ee_pos'][:];u=t['obs/ee_ori'][:];w=t['obs/gripper_states'][:];w=w[:,0]-w[:,1]
   ch=np.where(np.diff(np.sign(a[:,6]))!=0)[0]
   print(i,len(a),a[0,6],a[-1,6],ch,'start',x[0],'end',x[-1],'q0',u[0],'qf',u[-1])
   if i==0:
    for j in np.unique(np.r_[np.arange(0,len(a),10),len(a)-1,ch]):
     print(j,x[j],u[j],round(w[j],3),a[j].round(3))
   elif len(ch):
    for j in ch:print(j,x[j],u[j],round(w[j],3))

