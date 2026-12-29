"""One program per environment. No test observation is ever used to fit the program."""
from constant_plan import *
from base import torch,np,digest
from reconcile import bounded,run_patch,decode,vec,tube
from operator3 import Machine
from guide import embed
def run(q,z,d=None,remote=False):
 if d is None:p,h,_=tube(q.m,z)
 else:
  site=q.s['sites'].expand(len(z),-1)
  shift=(site+53)%144 if remote else site
  p,h,_=run_patch(q.m,z,shift,d.expand(len(z),-1,-1))
 return decode(h[:,-1],q.s['ext']),p,h[:,-1]
@torch.inference_mode()
def intervene(q,z):
 b=q.b;basis=b['basis'];L=b['length'];goal=b['cal'].mean(0)
 def mean(d):
  return torch.cat([run(q,x,d)[0]for x in z.split(8)]).mean(0)
 before=mean(None)
 d=basis[:1]*0
 probe=.018*L
 history=[]
 for k in range(3):
  response=mean(d)
  history.append(float((goal-response).norm()))
  J=torch.stack([(mean(d+probe*v[None])-response)/probe for v in basis])
  gram=J@J.T
  eye=torch.eye(2,device=z.device)
  alpha=torch.linalg.solve(gram+eye*(.004*gram.diagonal().mean()+1.e-11),J@(goal-response))
  d=bounded(d+.968*torch.einsum('i,isd->sd',alpha,basis)[None],.55*L)
 after=mean(d);history.append(float((goal-after).norm()))
 assert torch.isfinite(d).all()and torch.isfinite(after).all()
 return dict(delta=d,center=goal-before),dict(raw=before.tolist(),target=goal.tolist(),modified=after.tolist(),deviation=history,
      frac=float(vec(d)[0]/L))
@torch.inference_mode()
def fit():
 lock()
 mach=Machine(('tri',));q=mach.repairs['cup']
 result={};stats={}
 for c in configs():
  key=c['key']
  with np.load(CDF/(key+'.npz'))as f:x=f['images']
  assert x.shape==(16,6,128,128,3)
  z=embed(mach.net,mach.pca,x)
  result[key],stats[key]=intervene(q,z)
  print(key,[round(i*1000,2)for i in stats[key]['deviation']],flush=True)
 mach.verify();file=M/'constant.pt'
 temp=file.with_suffix('.temp.pt')
 torch.save(dict(tri=digest(q.m),programs=result),temp);temp.replace(file)
 save(R/'constant_calibration.json',stats)
@torch.inference_mode()
def solve(q,z,prog,mode):
 r,p,h=run(q,z)
 d=prog['delta']
 e,ep,eh=run(q,z,d)
 a,wp,wh=run(q,z,d,True)
 values=dict(raw=r,edit=e,remote=a,center=r+prog['center'],fixed=torch.zeros_like(r))
 action=values[mode].clamp(-.026,.026)[0]
 assert torch.isfinite(action).all()
 return action.tolist(),dict(positions={k:v[0].tolist()for k,v in values.items()},prediction=[float((v-p).norm())for v in [ep,wp]],
    proposal=[float((v-h).norm())for v in [eh,wh]],write=float(d.norm()))
if __name__=='__main__':fit()
