"""New living-room episode convention. Only collect the four individual skills."""
from basket_files import *
import numpy as np,h5py
from scipy.spatial.transform import Rotation
from track import changes
words=['汤罐','奶酪盒','番茄酱罐','番茄酱瓶']
def get(k,i):
 with np.load(BD/(k+'_motor.npz'))as d:
  start,end=d['bounds'][i:i+2]
  return d['h'][start:end],d['a'][start:end]
def take(item):
 path=BD/(item['key']+'.hdf5')
 assert sha(path)==item['sha']
 k=item['key'];t=[];a=[];s=[];lens=[];markers=[]
 with h5py.File(path)as f:
  assert len(f['data'])==50
  for i in range(50):
   ep=f[f'data/demo_{i}']
   obs=ep['obs'];w=obs['gripper_states'][:];u=ep['actions'][:]
   assert abs(obs['joint_states'][:-1]-ep['states'][1:,1:8]).mean()<.01
   h=np.c_[obs['ee_pos'][:],obs['ee_ori'][:],w[:,0]-w[:,1],u[:,-1]]
   t.append(h);a.append(u);s.append(ep['states'][0]);lens.append(len(u))
   marks=changes(h);b,e=max(marks,key=lambda r:r[1]-r[0])
   markers.append((b,e,len(marks),len(u)))
 res=dict(h=np.concatenate(t),a=np.concatenate(a),state=np.stack(s),bounds=np.r_[0,np.cumsum(lens)],events=np.asarray(markers))
 assert np.isfinite(res['h']).all() and np.isfinite(res['a']).all()
 np.savez(BD/(k+'_motor.npz'),**res)
 z=np.asarray(markers)[:40]
 print(k,len(res['a']),res['state'].shape,z.min(0),z.max(0),flush=True)
def event(h):
 b,e=max(changes(h),key=lambda r:r[1]-r[0])
 return b,min(b+7,e-1),e
def waypoint(h):
 b,g,e=event(h)
 i=np.r_[np.linspace(1,b,11),np.linspace(g,e-1,11)].round().astype(int)
 return i
def median(h):
 med=np.median(h,0)
 for k in range(len(med)):med[k,3:6]=Rotation.from_rotvec(h[:,k,3:6]).mean().as_rotvec()
 return med
def describe(k):
 seq=[];poses=[];parts=[];idx=[]
 for i in range(40):
  h,a=get(k,i);b,g,e=event(h)
  y=waypoint(h)
  seq.append(h[y,:7]);poses.append(h[g,:3]);idx.append([b,g,e,len(h)])
 z=np.stack(seq);med=median(z);t=med.copy()
 t[:,3:6]=Rotation.from_rotvec(med[:,3:6]).as_euler('xyz')
 print(k,'spread grasp and release mm',np.round(z[:,[11,21],:3].std(0)*1000,1))
 print('marker quantiles',np.round(np.percentile(idx,[15,50,85],0)))
 for j in [0,4,8,10,11,12,14,17,20,21]:print(j,t[j].round(3))
def starts():
 from initset import safe
 plan=metadata()
 audit={}
 for k in BK+('pair',):
  v=safe(init(k))
  np.save(BD/(k+'_official.npy'),v)
  key=lambda arr:{row.tobytes()for row in arr}
  audit[k]=dict(count=len(v),distinct=len(key(v)),hash=sha(BD/(k+'_official.npy')))
 assert audit['pair']['count']==50
 for k in BK:
  with np.load(BD/(k+'_motor.npz'))as d:x=d['state']
  audit[k].update(complete_overlaps=len(key(v)&key(x[:40])),eval_overlaps=len(key(v)&key(x[40:])))
 print(audit,flush=True);save(R/'basket_split.json',audit)
def run():
 plan=metadata()
 if 'starts'in sys.argv:starts();return
 for item in plan['entries']:
  k=item['key']
  if len(sys.argv)>1 and k not in sys.argv:continue
  take(item);describe(k)
if __name__=='__main__':run()
