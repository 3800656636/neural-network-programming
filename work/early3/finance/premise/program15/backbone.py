from pathlib import Path
import numpy as np,torch,time,math
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(3)
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_float32_matmul_precision('highest')
def T(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
def ar(x):return x.detach().cpu().numpy()

archs=['att','gru','cnn'];dims={'att':32,'gru':24,'cnn':16}
def nll(p,y):
 m,s=p.unbind(-1)
 return .968619589+s.log()+3*torch.log1p(((y-m)/s).square()/5)
class Block(nn.Module):
 def __init__(self,kind,d):
  super().__init__();self.kind=kind
  if kind=='att':self.f=nn.TransformerEncoderLayer(d,4,d*2,0.,activation='gelu',batch_first=True,norm_first=True)
  elif kind=='gru':self.f=nn.GRU(d,d,batch_first=True)
  else:self.f=nn.Sequential(nn.Conv1d(d,d,5,padding=2),nn.SiLU(),nn.Conv1d(d,d,3,padding=1))
 def forward(self,x):
  if self.kind=='att':return self.f(x)
  if self.kind=='gru':return self.f(x)[0]
  return x+self.f(x.transpose(1,2)).transpose(1,2)
class Writer(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.mix=nn.Sequential(nn.Linear(6*d,2*d),nn.SiLU(),nn.Linear(2*d,4*d))
  self.norm=nn.LayerNorm(d)
 def forward(self,features,old,peer):
  v,g=self.mix(torch.cat([features,old,peer],1).flatten(1)).chunk(2,1)
  v=self.norm(v.reshape_as(old));g=(g.reshape_as(old)-.55).sigmoid()
  return old+g*(v-old),v
class Net(nn.Module):
 def __init__(self,kind,top=False):
  super().__init__();d=dims[kind];self.d=d;self.top=top
  self.emb=nn.Linear(4,d);self.pos=nn.Parameter(torch.randn(1,20,d)*.1)
  self.layers=nn.ModuleList(Block(kind,d) for _ in range(2))
  self.cells=nn.ModuleList(Writer(d) for _ in range(2))
  self.head=nn.Sequential(nn.Linear(d*4,64),nn.SiLU(),nn.Linear(64,40))
 def encode(self,x):
  a=x.asinh()
  h=self.emb(torch.stack([a,a.abs(),a.cumsum(1)/5,a.abs().cumsum(1)/10],2))+self.pos
  l=self.layers[0](h);r=self.layers[1](l)
  def pool(w):return torch.stack([w.mean(1),w[:,-1]],1)
  return pool(r if self.top else l),pool(r)
 def empty(self,x):return x.new_zeros(len(x),2,2,self.d)
 def step(self,H,m):
  l,v=self.cells[0](H[0],m[:,0],m[:,1])
  h,u=self.cells[1](H[1],m[:,1],l)
  return torch.stack([l,h],1),torch.stack([v,u],1)
 def read(self,m):
  r,s=self.head(m.flatten(1)).chunk(2,1)
  return torch.stack([.35*r.tanh(),.05+F.softplus(s)],2)
 def forward(self,x,n=9):
  h=self.encode(x);m=self.empty(x);ps=[]
  for j in range(n):
   m,_=self.step(h,m);ps.append(self.read(m))
  return torch.stack(ps,1)
def make(name):
 kind,sd,condition=name.split('_')
 torch.manual_seed(int(sd));return Net(kind,condition=='top').to(device)
