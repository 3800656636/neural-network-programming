"""Camera-only analysis on real robot trajectories; uses no recorded command, semantic label,
proprioception, object annotation or reward. Probe geometry comes from the three known translation
ports. A writer only sees fixed, context-conditioned basis responses. Inverse read uses the next
observed image after the fact; persistence test consumes only PRIOR observations.
"""
from models import *
from field import real_model
from bank import fetch
import itertools,sys
def apply(m,x,a,site,val,gain=1.,off=0):
 return m(x,a,Program(((site+off)%144)+576,val,val.new_full(site.shape,float(gain))))[0][:,-1]
def diff(p,q):return (p-q).square().mean((1,2))
def infer(p,y,J):
 # Least squares inverse dynamics in a three-dimensional subspace with a mild, scale-invariant ridge.
 J=J.flatten(2)
 g=J@J.transpose(1,2)
 e=(J@(y-p).flatten(1).unsqueeze(-1)).squeeze(-1)
 reg=g.diagonal(dim1=1,dim2=2).mean(-1)*.12+1.e-8
 coef=torch.linalg.solve(g+torch.diag_embed(reg[:,None].expand(-1,3)),e.unsqueeze(-1)).squeeze(-1)
 return coef/coef.norm(dim=1,keepdim=True).clamp_min(1.)
def analyze(m,x,y,prev,calibration,chosen):
 n=len(x);a=x.new_zeros((n,3,4,7));a[:,:,:,6]=.5
 # All command histories constant. A distinct pair of fixed probes per motor axis, magnitude 0.45.
 p,h,*_=m(x,a);p=p[:,-1]
 vs=[];qs=[]
 for j in range(3):
  u=a.clone();u[:,-1,:,j]=.45
  q,H,*_=m(x,u);u[:,-1,:,j]=-.45
  r,G,*_=m(x,u)
  vs.append(.5*(H[:,-1]-G[:,-1]))
  qs.append(.5*(q[:,-1]-r[:,-1]))
 U=torch.stack(qs,1);V=torch.stack(vs,1)
 site=V.square().mean((1,3)).topk(32).indices
 B=torch.stack([fetch(v,site)for v in vs],1)
 def response(where,off):
  return torch.stack([.5*(apply(m,x,a,where,v,off=off)-apply(m,x,a,where,-v,off=off))for v in B.unbind(1)],1)
 J=response(site,0)
 wrong=response(site,53)
 coeff=infer(p,y,J);bad=infer(p,y,wrong);native=infer(p,y,U)
 # Future prediction uses ONLY the estimated direction of the previous observed movement.
 old=torch.cat((prev,coeff[:-1]))
 value=(old[...,None,None]*B).sum(1)
 candidates=[0,.25,.50,.75,1.,1.25,1.5,2.]if calibration else [chosen,-chosen]
 data=[diff(p,y)]
 for amp in candidates:
  data.append(diff(apply(m,x,a,site,value,amp),y))
 if not calibration:
  data.append(diff(apply(m,x,a,site,value,chosen,53),y))
  data.append(diff(x[:,-1],y))
  direct=a.clone();direct[:,-1,:,:3]=.45*chosen*old[:,None,:]
  data.append(diff(m(x,direct)[0][:,-1],y))
 # Test simultaneous pair instructions. Enumerate all sign pairs. Each replay uses newly mixed edits,
 # no live command, no target-specific fitting or physical state enters the model.
 mixed=[]
 if not calibration:
  for j,k in itertools.combinations(range(3),2):
   for u,v in itertools.product((-1,1),repeat=2):
    pred=apply(m,x,a,site,(B[:,j]*u+B[:,k]*v)*.7)
    mixed.append(diff(pred,y))
 arr=torch.cat([torch.stack(data,-1),coeff,bad,native,old]+([torch.stack(mixed,-1)]if mixed else []),-1)
 return coeff[-1:],arr
@torch.inference_mode()
def run(calibration):
 m=real_model();h=digest(m)
 chosen=None if calibration else float(read(M/'vision_gain.json')['gain'])
 episodes=range(70,80) if calibration else range(80,100)
 allrows=[];start=time.time()
 for i in episodes:
  # The only data loaded are image embeddings and the index of the last observed frame.
  with np.load(L/f'real/ep{i}.npz')as f:
   z=tensors(f['x']);times=f['t']
  if len(z)<5 and calibration:continue # ep 79 has no valid four-frame window
  prev=z.new_zeros(1,3);r=[]
  for k in range(0,len(z)-3,8):
   ids=torch.arange(k,min(k+8,len(z)-3),device=z.device)[:,None]
   x=z[ids+torch.arange(3,device=z.device)];y=z[ids[:,0]+3]
   prev,result=analyze(m,x,y,prev,calibration,chosen)
   r.append(result.cpu().numpy())
  A=np.concatenate(r)
  allrows.append(np.c_[np.full(len(A),i),np.arange(len(A)),times[2:-1],A])
  print('dev' if calibration else 'test',i,len(A),round(time.time()-start,2),flush=True)
 assert h==digest(m)
 if calibration:
  grid=[0,.25,.50,.75,1.,1.25,1.5,2.]
  mean=np.mean([A[1:,4:4+len(grid)].mean(0)for A in allrows],0)
  record=dict(sha=h,gain=grid[int(mean.argmin())],grid=grid,loss=mean)
  dump(M/'vision_gain.json',record)
  print(record,flush=True)
 else:
  assert read(M/'vision_gain.json')['sha']==h
  cols=['episode','window','t','neutral','carry','reverse','shifted','hold','direct']+[f'{k}{i}'for k in ('coef','wrong','pulse','previous')for i in range(3)]+[f'mix_{j}_{k}_{u}_{v}'for j,k in itertools.combinations(range(3),2)for u,v in itertools.product((-1,1),repeat=2)]
  A=np.vstack(allrows);assert A.shape[1]==len(cols)
  np.savez_compressed(R/'vision_only.npz',rows=A,cols=cols)
if __name__=='__main__':
 if 'test'not in sys.argv:run(True)
 run(False)
