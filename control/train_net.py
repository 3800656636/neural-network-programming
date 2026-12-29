import numpy as np, math, time, torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
def npar(x):return sum(p.numel()for p in x.parameters())
class Sensor(nn.Module):
 def __init__(self,d=24):
  super().__init__()
  self.encoder=nn.Sequential(nn.Linear(12,48),nn.SiLU(),nn.Linear(48,d))
  self.prop=nn.Sequential(nn.Linear(2*d,64),nn.SiLU(),nn.Linear(64,d),nn.LayerNorm(d))
  self.gate=nn.Linear(2*d,d)
  self.out=nn.Sequential(nn.Linear(d,48),nn.SiLU(),nn.Linear(48,12))
 def forward(self,x,trace=False,program=None):
  # The history difference is on the sensor channels, with no decoder for position/velocity, no command during training.
  z=self.encoder(x[:,1]-x[:,0]);h=torch.zeros_like(z);states=[]
  for j in range(3):
   p=self.prop(torch.cat([z,h],1))
   states.append(p)
   if program is not None:p=program[:,j] if program.ndim==3 else program
   a=self.gate(torch.cat([p,h],1)).sigmoid()
   h=h+a*(p-h)
  y=x[:,1]+self.out(h)
  return (y,torch.stack(states,1),h) if trace else y
def train(s,frames):
 torch.manual_seed(s+220059)
 obs=torch.from_numpy(frames)
 model=Sensor();assert npar(model)==9508
 steps=2400; batch=torch.randint(len(obs),(steps,256),generator=torch.Generator().manual_seed(s+17005))
 opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.001)
 losses=[];tic=time.time()
 for j,idx in enumerate(batch):
  opt.param_groups[0]['lr']=.0025*(.1+.9*math.cos(j*math.pi*.5/steps)**2)
  opt.zero_grad(set_to_none=True)
  x=obs[idx]
  e=F.mse_loss(model(x[:,:2]),x[:,2]);e.backward();opt.step()
  if j%200==199:losses.append(float(e.detach()))
 model.eval().requires_grad_(False)
 with torch.no_grad():
  y,p,_=model(obs[:512,:2],True)
  assert torch.isfinite(y).all()and p.shape==(512,3,24)
  weights={k:v.numpy()for k,v in model.state_dict().items()}
 return weights
