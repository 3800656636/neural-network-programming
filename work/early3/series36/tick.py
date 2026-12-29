# Neural modules only. No task physics or simulator imported by the stand-alone runner.
from torch import nn
import torch
import torch.nn.functional as F
def one(x,n):return F.one_hot(x.long(),n).float()
def obsfeat(st):return torch.cat([one(st//4,24),one(st%4,4)],-1)
def instr(token):
 return torch.cat([one(token[...,j]-int(j==4),n) for j,n in enumerate([5,5,5,2,5])],-1)
def inputfeat(st,t,pc,c):return torch.cat([obsfeat(st),instr(t),one(pc,8),one(c,5)],-1)
def block(i,h,o):return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,o))
def split(y,sz):return tuple(t.argmax(-1) for t in y.split(sz,-1))
class Sense(nn.Module):
 def __init__(self):
  super().__init__();self.net=block(64,160,28)
 def forward(self,im):return self.net(im)
 def code(self,im):
  a,b=split(self(im),[24,4]);return a*4+b
class Body(nn.Module):
 def __init__(self):
  super().__init__();self.net=block(33,96,28)
 def forward(self,s,a):return self.net(torch.cat([obsfeat(s),one(a,5)],-1))
 def code(self,s,a):
  x,v=split(self(s,a),[24,4]);return x*4+v
class Factors(nn.Module):
 def __init__(self):
  super().__init__();self.guard=block(33,64,3);self.choose=block(13,48,5);self.flow=block(23,64,15)
 def forward(self,s,t,p,c,teacher=None):
  v=self.guard(torch.cat([obsfeat(s),one(t[:,0],5)],1))
  q=one(v.argmax(1) if teacher is None else teacher,3)
  ac=self.choose(torch.cat([q,one(t[:,1],5),one(t[:,2],5)],1))
  flow=self.flow(torch.cat([q,one(t[:,3],2),one(t[:,4]-1,5),one(p,8),one(c,5)],1))
  return torch.cat([v,ac,flow],1)
class Joint(nn.Module):
 def __init__(self,dim=93):
  super().__init__();self.net=block(63,dim,23)
 def forward(self,s,t,p,c):return self.net(inputfeat(s,t,p,c))
class Auto(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.GRU(68,64);self.fc=nn.Linear(64,23)
 def forward(self,x,h=None):
  if x.ndim==2:x=x[None]
  z,h=self.net(x,h)
  return self.fc(z),h
def load_machine(s,root='models'):
 d=torch.load(str(root)+f'/d6_{s}.pt',map_location='cpu',weights_only=True)
 modules={k:factory() for k,factory in [('eye',Sense),('body',Body),('fact',Factors),('joint',Joint),('auto',Auto)]}
 for k,m in modules.items():m.load_state_dict(d[k]);m.eval().requires_grad_(False)
 return modules
@torch.inference_mode()
def execute(mod,im,program,steps,mode='fact',patch=None):
 # Runtime is a fixed tick, generic categorical reads and a matrix-indexed instruction tape.
 # Actual action, next state, pointer, counter and stop bit are network outputs.
 eye,body=mod['eye'],mod['body']
 st=eye.code(im);initial=st.clone();i=torch.arange(len(st))
 p=torch.zeros_like(st);c=p.clone();prev=c;prevh=None
 al=[];frozen=torch.zeros_like(st).bool()
 if patch is not None:patch.start(st)
 for j in range(steps):
  t=program[i,p]
  if mode=='auto':
   y,prevh=mod['auto'](torch.cat([inputfeat(st,t,p,c),one(prev,5)],1),prevh);y=y[0]
  else:y=mod[mode](st,t,p,c)
  _,a,p1,c1,end=split(y,[3,5,8,5,2])
  if patch is not None:a,p1,c1,end=patch.command(j,st,t,p,c,a,p1,c1,end)
  s1=body.code(st,a)
  if patch is not None:s1=patch.state(j,st,a,s1)
  st=torch.where(frozen,st,s1);p=torch.where(frozen,p,p1);c=torch.where(frozen,c,c1)
  frozen=frozen|end.bool()
  al.append(torch.stack([st,a,p,c,frozen],1).byte())
  prev=a
  if frozen.all():break
 return initial,torch.stack(al)

