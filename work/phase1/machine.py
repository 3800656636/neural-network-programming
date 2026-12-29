"""Action-conditioned 5-round NSM. Inputs contain no episode ID, task name, reward, language or simulator state."""
import torch,math
from torch import nn
from torch.nn import functional as F
def mlp(a,b,c):
 return nn.Sequential(nn.LayerNorm(a),nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))
class NSM(nn.Module):
 def __init__(self):
  super().__init__()
  self.action=mlp(28,256,64)
  self.observe=mlp(128*2+64,512,256)
  self.queries=nn.Parameter(torch.randn(16,256))
  self.pos=nn.Parameter(torch.randn(1,144,128)*.02)
  self.memory=mlp(256*2,512,256)
  self.step=nn.Parameter(torch.randn(5,64))
  self.context=mlp(128+256*2+64,768,512)
  self.make=nn.Sequential(mlp(512+256+128+64,1536,768),nn.LayerNorm(768),nn.SiLU(),nn.Linear(768,256))
  self.compare=mlp(512+256*2,384,2)
  self.generator=mlp(256+128+64,768,128)
  self.mix=nn.Sequential(nn.Conv2d(128,256,3,padding=1),nn.SiLU(),nn.Conv2d(256,128,3,padding=1))
  self.scale=nn.Parameter(torch.tensor(-1.))
 def forward(self,z,a,program=None):
  # Three past observations z[0:3], previous two action chunks and one candidate.
  b=len(z);u=self.action(a.flatten(-2))[:,:,None].expand(-1,-1,144,-1)
  old=self.observe(torch.cat((z[:,:-1],z[:,1:]-z[:,:-1],u[:,:-1]),-1))
  x=z[:,-1];hist=self.memory(old.transpose(1,2).flatten(-2))
  slots=(hist@self.queries.T/16).softmax(-1)
  bank=slots.transpose(1,2)@hist/slots.sum(1).unsqueeze(-1).clamp_min(.0001)
  ctx=self.context(torch.cat((x+self.pos,hist,slots@bank,u[:,-1]),-1))
  prev=torch.zeros_like(hist);d=torch.zeros_like(x)
  trace=[];pred=[];gates=[]
  for k in range(5):
   tick=self.step[k].expand(b,144,64)
   raw=self.make(torch.cat((ctx,prev,d,tick),-1))
   prop=raw if program is None else program(k,raw)
   gate=self.compare(torch.cat((ctx,prev,prop),-1)).softmax(-1)
   prev=prev*gate[...,:1]+prop*gate[...,1:]
   delta=self.generator(torch.cat((prev,x,u[:,-1]),-1))
   d=(delta+self.mix(delta.transpose(1,2).reshape(b,128,12,12)).flatten(2).transpose(1,2))*self.scale.exp()
   trace.append(prop);pred.append(x+d);gates.append(gate)
  return torch.stack(pred,1),torch.stack(trace,1),torch.stack(gates,1),slots
class Program:
 # User-specified external storage, up to 32 independently addressed writes per scene.
 def __init__(self,addresses,values,gains):
  assert addresses.ndim==2 and addresses.shape[1]<=32 and values.shape==(*addresses.shape,256)
  assert ((addresses>=0)&(addresses<720)).all() and gains.shape==addresses.shape
  self.edits=values.new_zeros(len(values),720,256).scatter_add_(1,addresses[...,None].expand_as(values),values*gains[...,None])
 def __call__(self,k,h):
  return h+self.edits[:,k*144:(k+1)*144].to(h.dtype)

