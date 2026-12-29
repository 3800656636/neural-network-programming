"""Denoising pretraining from shuffled Mel arrays only. No metadata or class IDs."""
import torch,math,time,json,numpy as np
from torch import nn
from pathlib import Path
torch.set_num_threads(1)
class Listener(nn.Module):
 def __init__(self):
  super().__init__()
  def block(n,h):
   return nn.Sequential(nn.Conv1d(n,h,5,padding=2),nn.BatchNorm1d(h),nn.GELU(),nn.AvgPool1d(2))
  self.enc=nn.Sequential(block(40,64),block(64,80),block(80,96),nn.Flatten(),nn.Linear(96*6,96),nn.LayerNorm(96))
  self.cell=nn.Sequential(nn.Linear(144,144),nn.SiLU(),nn.Linear(144,48),nn.LayerNorm(48))
  self.gate=nn.Linear(96,48)
  self.out=nn.Sequential(nn.Linear(48,256),nn.SiLU(),nn.Linear(256,1920))
 def forward(self,x,writes=None):
  z=self.enc(x);h=z.new_zeros(len(z),48);bank=[]
  for j in range(3):
   p=self.cell(torch.cat([z,h],-1));bank.append(p)
   if writes is not None:p=writes[:,j]
   h=h+(p-h)*self.gate(torch.cat([p,h],1)).sigmoid()
  return self.out(h).reshape(-1,40,48),torch.stack(bank,1)
def train(fold):
 torch.manual_seed(283001+fold)
 f=Path(f'models/listener_{fold}.pt')
 if f.is_file():return
 x=torch.from_numpy(np.load(f'data/voiceTrain_{fold}.npy'))
 assert x.shape==(2000,40,48)
 net=Listener()
 torch.save(net.state_dict(),f'models/listener_{fold}_start.pt')
 steps=1400;b=64;lr=.0025
 opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.002)
 tic=time.time();values=[]
 for j in range(steps):
  clean=x[torch.randint(len(x),(b,))]
  corrupted=clean+torch.randn_like(clean)*.04
  t=torch.randint(43,(b,1));r=torch.randint(37,(b,1))
  mask=torch.zeros_like(clean,dtype=torch.bool)
  mask[torch.arange(b)[:,None],r+torch.arange(4)]=True
  mask.transpose(1,2)[torch.arange(b)[:,None],t+torch.arange(6)]=True
  corrupted[mask]=0.
  opt.param_groups[0]['lr']=lr*(.06+.94*math.cos(math.pi*.5*j/steps)**2)
  opt.zero_grad(set_to_none=True)
  y,_=net(corrupted)
  loss=((y-clean).square()*(1+mask.float())).mean()
  loss.backward()
  torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
  opt.step()
  if (j+1)%200==0:
   v=float(loss.detach())
   print(fold,j+1,round(v,5),round(time.time()-tic,1),flush=True);values.append(v)
 net.eval().requires_grad_(False)
 with torch.no_grad():
  y,p=net(x[:64]);u,v=net(x[:64],p)
  assert torch.equal(y,u) and torch.equal(p,v)
  assert torch.isfinite(y).all()
 Path(f'raw/listener_{fold}.json').write_text(json.dumps(dict(n=len(x),steps=steps,batch=b,secs=time.time()-tic,params=sum(v.numel()for v in net.parameters()),loss=values)))
 torch.save(net.state_dict(),f)
if __name__=='__main__':
 for i in range(6):train(i)

