"""Runtime for exported functions. Only NumPy and PyTorch; no full predictor or simulator.
Run python library.py beside out/. Raw feature conversion lives in the individual data modules.
"""
import torch,numpy as np
from pathlib import Path
from torch.nn import functional as F
root=Path(__file__).resolve().parent/'out'
def load(name):
 return torch.load(root/name,weights_only=True,map_location='cpu')
class Tip:
 def __init__(self):
  self.s=load('physics/will_tip.pt')
 def __call__(self,r):
  # mass kg, height m, width m, push height fraction, damping s^-1,
  # push duration s, horizontal force N. Angles start upright, no slip.
  a=torch.as_tensor(r,dtype=torch.float64)
  h=(((a+.001).log()-self.s['mu'])/self.s['sd']).float()
  w=self.s['weights']
  for j in ['0','2','4','6']:
   h=F.linear(h,w[j+'.weight'],w[j+'.bias'])
   h=torch.tanh(h) if j=='6' else F.silu(h)
  return ((h[...,0]-self.s['threshold'])*self.s['sign']>0).numpy()
 def critical_force(self,body):
  body=np.atleast_2d(body);lo=np.zeros(len(body));hi=body[:,0]*9.81*6
  test=lambda f:self(np.column_stack((body,f)))
  valid=(~test(lo))&test(hi)
  for _ in range(12):
   c=(lo+hi)*.5
   yes=test(c)
   hi=np.where(yes,c,hi);lo=np.where(yes,lo,c)
  return np.where(valid,hi,np.nan)
class Program:
 def __init__(self,domain):
  self.state=load(domain+'/export.pt')
  self.names=self.state['program']
 def __call__(self,tokens):
  s=self.state
  x=((torch.as_tensor(tokens,dtype=torch.float32)-s['mean'])/s['std']).clamp(-10,10)
  h=a=F.linear(x,*s['code']['stem']).tanh()
  for r,(g,v,res) in enumerate(s['code']['layers']):
   n=1<<r
   z=torch.cat([h,F.pad(h[:,:-n],(0,0,n,0)),a],-1)
   h=h[:,:,res]
   h=h+F.linear(z,*g).sigmoid()*(F.linear(z,*v).tanh()-h)
  vec=torch.cat([h.mean(1),h.std(1),h.amax(1),h.amin(1),h.diff(dim=1).abs().amax(1)],1)
  scores=vec[:,s['address']]*s['sign']-s['cuts']
  return dict(zip(self.names+['program'],[*(scores>0).numpy().T,(scores>0).all(1).numpy()]))
if __name__=='__main__':
 d=np.load(root/'physics/design.npz')
 print('first 5 critical forces (N)',Tip().critical_force(d['body'][:5]))
 for f in sorted(root.glob('*/test.npy')):
  q=Program(f.parent.name)
  print(f.parent.name,q(np.load(f,mmap_mode='c')[:4]))
