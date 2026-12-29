"""Anonymous response axes. Ports 0..2 are supplied as an unordered translation group.
A private signed permutation is only for this diagnostic. No physical state inputs or text labels.
The decoder has access to learned binary mode and native directional response coefficients only.
"""
from field import real_model
from models import *
import itertools
def readout(m,x,a,z):
 # Candidate real action vs no translation, keeping rotations and grip fixed in both.
 neutral=a.clone();neutral[:,-1,:,:3]=0.
 base=a.clone();base[:,-1]=0.
 rep=lambda u:m(x,u)[1].mean(2).flatten(1)
 h=rep(a);p=rep(neutral);zero=rep(base)
 status=(h-zero-z[0])@z[1]-z[2]
 Q=[]
 for j in range(3):
  probe=neutral.clone();probe[:,-1,:,j]=.45;L=rep(probe)
  probe[:,-1,:,j]=-.45;R=rep(probe)
  Q.append(.5*(L-R))
 B=torch.stack(Q,1);A=B@B.transpose(1,2)
 lam=A.diagonal(dim1=1,dim2=2).mean(1)*.03
 weights=torch.linalg.solve(A+torch.diag_embed(lam[:,None].expand(-1,3)),(B@(h-p).unsqueeze(-1))).squeeze(-1)
 return weights,status
@torch.inference_mode()
def produce():
 m=real_model();h=digest(m)
 z=np.load(M/'Cstate.npz');z=(tensors(z['mu']),tensors(z['q']),float(z['offset']))
 order=np.random.default_rng(481627).permutation(3);signs=np.random.default_rng(975124).choice([-1,1],size=3)
 matrix=np.eye(3)[:,order]*signs
 # Identity hidden for matching, only used during the scoring stage.
 np.save(R/'axis_key.npy',matrix)
 out=[]
 for i in range(35,70):
  with np.load(L/f'real/ep{i}.npz')as f:
   X=tensors(f['x']);a=tensors(f['a'])
  if len(X)<4:continue
  for start in range(0,len(X)-3,12):
   ids=torch.arange(start,min(start+12,len(X)-3),device=X.device)[:,None]+torch.arange(3,device=X.device)
   v,s=readout(m,X[ids],a[ids],z)
   out.append(np.c_[np.full(len(ids),i),ids[:,0].cpu().numpy(),v.cpu().numpy()@matrix,s.cpu().numpy()])
  print('anonymous',i,flush=True)
 assert h==digest(m)
 # No pose, original command, task names, image pixels or axes labels.
 np.save(M/'anonymous_motion.npy',np.vstack(out))
if __name__=='__main__':produce()
