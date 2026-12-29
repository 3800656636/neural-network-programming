"""Shared frozen-program transfer challenge. Real data are logged, the fault is synthetic.
No substitution of the correct action in a written branch. Score inputs and policy inputs are separated.
"""
from models import *
from field import field,real_model
from real_read import read_segment
from bank import fetch
import sys
class Reader:
 def __init__(self,key):
  self.m=real_model()if key=='C'else model(key)
  self.sha=digest(self.m)
  self.key=key
  self.b=np.load(M/('Cstate.npz' if key=='C' else 'basis_'+key+'.npz'))
  self.mu=tensors(self.b['mu'if key=='C'else 'cm']);self.q=tensors(self.b['q']);self.b0=float(self.b['offset'])
 def status(self,x,a):
  # Completed previous window only.
  b=a.clone();b[:,-1]=0
  d=(self.m(x,a)[1]-self.m(x,b)[1]).mean(2).flatten(1)
  return (d-self.mu)@self.q-self.b0
 def start(self,x,u):
  # Only damaged input and a neutral reference available to the writer.
  z=u.clone();z[:,-1,:,:3]=0
  p,v,*_=self.m(x,u);q,w,*_=self.m(x,z)
  delta=v[:,-1]-w[:,-1]
  address=delta.square().mean(-1).topk(32).indices
  return p[:,-1],q[:,-1],address,fetch(delta,address)
 def write(self,x,u,where,delta,gain,shift=0):
  g=gain[:,None].expand_as(where)
  if shift:where=(where+shift)%144
  return self.m(x,u,Program(where+576,delta,g))[0][:,-1]
def frame_errors(x,y):return (x-y).square().mean((1,2))
def stream(key,train=False):
 if key=='C':
  import pyarrow.parquet as pq
  f=pq.read_table(L/'real/robot.parquet',columns=['observation.state','episode_index'])
  ee=np.stack(f['observation.state'].to_numpy())[:,-1];interval=np.flatnonzero(np.diff(f['episode_index'].to_numpy(),prepend=-1))
  for i in (range(70,80)if train else range(80,100)):
   with np.load(L/f'real/ep{i}.npz')as d:
    z=tensors(d['x']);u=tensors(d['a'])
    on=ee[interval[i]+d['t'][2:-1]]>.5
   if len(on)>1:yield i,z,u,on
 else:
  tasks=['bowl','close'] if train else ['combo']
  for task in tasks:
   import h5py
   with h5py.File('data/'+task+'.hdf5')as f:
    for i in (range(40,45)if train else range(50)):
     z,u=get(task,i)
     state=f['data/demo_'+str(i)+'/obs/gripper_states'][:]
     t=9+4*np.arange(len(z)-3);on=(state[t,0]-state[t,1])<.04
     yield i+(50 if task=='close'else 0),z,u,on
def chunks(key,train):
 for i,z,u,true in stream(key,train):
  # Skip j=0 to allow an exclusively past native read.
  for j in range(1,len(true),16):
   t=torch.arange(j,min(j+16,len(true)),device=z.device)
   x=z[t[:,None]+torch.arange(-1,4,device=z.device)]
   a=u[t[:,None]+torch.arange(-1,3,device=z.device)]
   yield i,j,x,a,tensors(true[j:j+len(t)]).bool()
@torch.inference_mode()
def calibrate(r):
 # Single-fault calibration. Never expose combined fault to gain selection.
 w=np.arange(0.,1.81,.15)
 errors=[]
 for i,j,x,a,on in chunks(r.key,True):
  X=x[:,1:4];Y=x[:,4];a=a[:,1:]
  losses=[]
  for single in [-1.,2.]:
   damaged=a.clone();damaged[:,-1,:,:3]/=single
   p,q,ad,d=r.start(X,damaged)
   vals=[frame_errors(r.write(X,damaged,ad,d,d.new_full((len(x),),float(c*(single-1)))),Y)for c in w]
   losses.append(torch.stack(vals,1).cpu().numpy())
  errors.append(np.mean(losses,0))
 e=np.vstack(errors).mean(0);j=int(e.argmin())
 # Do not update original network or decoder parameters.
 record=dict(coef=float(w[j]),grid=w,joint_mean_mse=e,sha=r.sha)
 dump(M/f'gain_{r.key}.json',record);print(r.key,'calibrated',w[j],e,flush=True)
 return float(w[j])
def damage(u,on):
 # Test bench only. Simulate reversed telemetry transmitted at half gain while the gripper is closed.
 a=u.clone();a[on,-1,:,:3]*=-.5
 return a
@torch.inference_mode()
def run(key):
 r=Reader(key);rate=calibrate(r);cols=['off','intact','direct_gate','sense_edit','all','oracle_gate','wrong','sign','gain','reverse_rule','removed']
 logs=[]
 for i,j,x,a,on in chunks(key,False):
  X=x[:,1:4];Y=x[:,4];act=a[:,1:]
  prev=r.status(x[:,:3],a[:,:3]);mask=prev>0
  damaged=damage(act,on)
  p,q,addr,delta=r.start(X,damaged)
  def edit(factor,m=mask,shift=0):
   return r.write(X,damaged,addr,delta,m.float()*(factor-1)*rate,shift)
  # The direct path is a separate reference baseline, not passed as donor.
  direct=damaged.clone();direct[mask,-1,:,:3]*=-2.
  truth=r.m(X,act)[0][:,-1]
  g=edit(-2.)
  pred=[p,truth,r.m(X,direct)[0][:,-1],g,edit(-2.,torch.ones_like(mask)),edit(-2.,on),edit(-2.,shift=53),edit(-1.),edit(2.),edit(.5),r.write(X,damaged,addr,delta,torch.zeros_like(prev))]
  assert torch.equal(pred[-1],p)
  # Candidate forecast losses used for online posterior only AFTER a row was acted on.
  mse=torch.stack([frame_errors(k,Y)for k in pred],-1)
  dist=torch.stack([frame_errors(k,truth)for k in pred],-1)
  log=torch.cat([on[:,None].float(),prev[:,None],mse,dist],1).cpu().numpy()
  logs.extend([[i,j+k,*q0]for k,q0 in enumerate(log)])
 assert r.sha==digest(r.m)
 rows=np.array(logs)
 np.savez_compressed(R/f'program_{key}.npz',arr=rows,cols=['episode','window','physical_state','readout']+cols+['dist_'+c for c in cols])
 episode=np.unique(rows[:,0]);m=np.stack([rows[rows[:,0]==i].mean(0)for i in episode])
 print(key,'epi',len(episode),'windows',len(rows),'balance',np.mean([(rows[rows[:,2]==b,3]>0).mean()if b else (rows[rows[:,2]==b,3]<=0).mean()for b in [0,1]]))
 print('mse',dict(zip(cols,m.mean(0)[4:4+len(cols)].round(6))),flush=True)
 print('distance',m.mean(0)[4+len(cols):].round(6),flush=True)
if __name__=='__main__':
 for key in sys.argv[1]:run(key)

