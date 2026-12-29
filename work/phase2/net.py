import os,sys,time,math,json,hashlib
import torch,numpy as np
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from prepare import data
D=64
R=4
def lag(x,i):return F.pad(x[:,:-i],(0,0,i,0))
class Circuit(nn.Module):
 def __init__(self,dim):
  super().__init__()
  self.stem=nn.Linear(dim,D)
  self.val=nn.Linear(3*D,D)
  self.gate=nn.Linear(3*D,D)
  self.out=nn.Linear(D,dim)
 def forward(self,x,patch=None):
  s=self.stem(x).tanh();states=[s];h=s
  for r in range(R):
   z=torch.cat([h,lag(h,1<<r),s],-1)
   a=self.gate(z).sigmoid()
   h=h+a*(self.val(z).tanh()-h)
   if patch is not None and r+1 in patch:
    h=patch[r+1](h)
   states.append(h)
  return self.out(h),states
class Plain(nn.Module):
 def __init__(self,dim):
  super().__init__()
  self.stem=nn.Linear(dim,D)
  self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(D,4,64,0.,batch_first=True,norm_first=True) for _ in range(2)])
  self.out=nn.Linear(D,dim)
 def forward(self,x):
  h=self.stem(x)
  f=torch.arange(32,device=x.device,dtype=x.dtype)
  t=torch.arange(x.shape[1],device=x.device,dtype=x.dtype)[:,None]*torch.exp(-f*.2)
  h=h+.15*torch.cat([t.sin(),t.cos()],1)
  a=[h]
  for block in self.blocks:
   h=block(h);a.append(h)
  return self.out(h),a
def fit(name,steps=1000):
 d=data(name)
 folder=Path('out')/name;folder.mkdir(parents=True,exist_ok=True)
 n,t,f=d['train'].shape
 x=torch.as_tensor(d['train'],device='cuda').float()
 mean=x.mean((0,1));std=x.std((0,1)).clamp_min(.0001)
 x=((x-mean)/std).clamp(-10,10)
 for key,cls in [('circuit',Circuit),('plain',Plain)]:
  dest=folder/(key+'.pt')
  if dest.exists():continue
  torch.manual_seed(7762)
  m=cls(f).cuda()
  opt=torch.optim.AdamW(m.parameters(),lr=.002,fused=True)
  start=time.time();hist=[]
  for i in range(steps):
   opt.param_groups[0]['lr']=.00016+.00184*(1+math.cos(i/steps*math.pi))/2
   j=torch.randint(n,(min(48,n),),device='cuda')
   target=x[j];mask=torch.rand(target.shape[:2]+(1,),device='cuda')<.25
   inp=torch.where(mask,0.,target+torch.randn_like(target)*.1)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    pred,_=m(inp)
    loss=(((pred-target)**2).mean(-1,keepdim=True)*(.10+.9*mask)).mean()
   opt.zero_grad(set_to_none=True);loss.backward()
   torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step()
   if i%200==0 or i+1==steps:
    hist.append((i,float(loss.detach())));print(name,key,hist[-1],round(time.time()-start,2),flush=True)
  assert np.isfinite(hist[-1][1])
  temp=dest.with_suffix('.tmp')
  torch.save(dict(weights=m.state_dict(),mean=mean,std=std,losses=hist,shape=[n,t,f],params=sum(p.numel()for p in m.parameters())),temp)
  temp.replace(dest)
if __name__=='__main__':
 torch.set_float32_matmul_precision('high')
 for arg in sys.argv[1:]:fit(arg)
