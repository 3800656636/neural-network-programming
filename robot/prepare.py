from pathlib import Path
import h5py,numpy as np,torch,json
torch.set_num_threads(3)
def read(task,i):
 with np.load(f'data/{task}_z/{i}.npz') as f:
  assert int(f['alignment'])==1
  return f['z'],f['a']
def align(task):
 with h5py.File('data/'+task+'.hdf5')as f:
  assert len(f['data'])==50
  e=[]
  for i in range(50):
   demo=f['data/demo_'+str(i)]
   j=demo['obs/joint_states'][:];s=demo['states'][:]
   e.append(np.abs(j[:-1]-s[1:,1:8]).mean())
   path=Path(f'data/{task}_z/{i}.npz')
   with np.load(path)as v:
    t=v['t'];a=demo['actions'][:].astype('f')[t[:-1,None]+1+np.arange(4)]
    if 'alignment'in v:assert np.array_equal(v['a'],a);continue
    z=v['z']
   np.savez(path,z=z,t=t,a=a,alignment=1)
  print(task,'mean lag 1 joint error',np.mean(e),flush=True)
  assert np.mean(e)<.01
def tensors(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def project(z,d):
 return (z-d['mean'])@d['proj']
def build():
 torch.manual_seed(139)
 for name in ('close','bowl','combo'):align(name)
 # Project using only 80 single skill train episodes. Keep natural relative variance.
 samples=[]
 for task in ['close','bowl']:
  for i in range(40):samples.append(read(task,i)[0].reshape(-1,768)[::10])
 v=tensors(np.concatenate(samples));mu=v.mean(0);v-=mu
 e,Q=torch.linalg.eigh(v.T@v/len(v))
 P=Q[:,-128:]/e[-128:].mean().sqrt()
 print('variance retained',float(e[-128:].sum()/e.sum()),flush=True)
 stats=dict(mean=mu,proj=P)
 torch.save(stats,'weights/project.pt')
 for task in ['close','bowl','combo']:
  for i in range(50):
   z,a=read(task,i);x=project(tensors(z),stats)
   np.savez(f'data/{task}_z/{i}.pca.npz',x=x.half().cpu().numpy(),a=a)
if __name__=='__main__':build()

