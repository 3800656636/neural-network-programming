from pathlib import Path
import numpy as np, torch, hashlib, time, csv, json
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
dev='cuda'
seeds=[3111,3112,3113]
def mlp(a,h,b):return nn.Sequential(nn.Linear(a,h),nn.SiLU(),nn.Linear(h,b))
class Visual(nn.Module):
 def __init__(self):
  super().__init__();self.stem=mlp(64,24,1)
  self.encode=mlp(12,125,48);self.read=mlp(48,48,4)
 def forward(self,im):
  return self.encode(self.stem(im).flatten(1))
def images(p,v):
 x=p[:,None]+torch.arange(-2,1,device=dev).view(1,3,1)*v[:,None]*.25
 def batch(x):
  u=31.5+x.reshape(-1,3,2,2)*16
  delta=(torch.arange(64,device=dev)-u[...,None])
  blobs=(-.5*(delta/2.2).square()).exp()
  r=(blobs[:,:,:,0,None,:]*blobs[:,:,:,1,:,None]*255).round().clamp(0,255)/(255*5.515)
  return torch.stack([r.sum(-2),r.sum(-1)],3).flatten(2,3)
 return torch.cat([batch(a) for a in x.split(384)])
class Bank(nn.Module):
 def __init__(self):
  super().__init__()
  self.left=nn.Parameter(torch.zeros(9,48,2));self.right=nn.Parameter(torch.zeros(9,2,48))
 def forward(self,m,a):
  return m+((m[:,None]@self.left[a])@self.right[a])[:,0]
def load(s):
 b=Visual();m=Bank()
 for model,name in [(b,'cam'),(m,'CamCL_R-2')]:
  model.load_state_dict(torch.load(f'nets/{name}_{s}.pt',map_location='cpu',weights_only=True))
  model.cuda().eval().requires_grad_(False)
 return b,m
def rng(s):return torch.Generator(device=dev).manual_seed(s)
def scenes(n,s,grouped=False,gap=0.):
 g=rng(s)
 def rand(*dim):return torch.rand(*dim,generator=g,device=dev)
 n0=n//16 if grouped else n
 p=gap+(.8-gap)*rand(n0,4)
 if grouped:
  p=p.repeat_interleave(16,0)*(((torch.arange(16,device=dev)[:,None]>>torch.arange(4,device=dev))%2)*2-1).repeat(n0,1)
 else:p=p*torch.where(rand(n,4)>.5,1,-1)
 grid=torch.cartesian_prod(*([torch.arange(-10,11,device=dev)]*2))
 grid=grid[(grid.square().sum(1)>=16)&(grid.square().sum(1)<=100)]/10
 v=grid[torch.randint(len(grid),(n0,2),device=dev,generator=g)].reshape(n0,4)
 return p,v.repeat_interleave(16,0) if grouped else v
def quant(y):return (y*10).round().int()
def rotate(v,j,pos):
 pair=v.view(-1,2,2)
 mask=(torch.arange(2,device=dev)==j[:,None])[:,:,None]
 sign=torch.where(pos,1.,-1.)[:,None,None]
 return torch.where(mask,sign*torch.stack([-pair[:,:,1],pair[:,:,0]],2),pair).flatten(1)
def op(j,pos):return j*4+torch.where(pos,1,2)
def linear(x,y,reg=1.e-5):
 x=x.double();y=y.double()
 mu=x.mean(0);std=x.std(0).clamp_min(1.e-6)
 z=(x-mu)/std
 w=torch.linalg.solve(z.T@z+torch.eye(x.shape[1],device=dev)*reg*len(x),z.T@(y-y.mean(0)))/std[:,None]
 return w.float(),(y.mean(0)-mu@w).float()
def out(x,w):return x@w[0]+w[1]

