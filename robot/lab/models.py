from pathlib import Path
import json, os, torch, time
import numpy as np
from machine import NSM,Program,mlp,nn,F
from train import make,get,digest,valid,tensors
from extend_nsm import frozen
from tree import fit as tree_fit,assign
L=Path('lab'); M=L/'memory';R=L/'record'
def dump(f,x):
 Path(f).write_text(json.dumps(x,ensure_ascii=False,indent=1,default=lambda o:o.tolist() if isinstance(o,np.ndarray) else o.item()),encoding='utf8')
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
class NSMB(NSM):
 """Same proposition ABI but a narrower generator and a different competitive memory."""
 def __init__(self):
  super().__init__()
  self.queries=nn.Parameter(torch.randn(8,256))
  self.make=nn.Sequential(mlp(960,896,512),nn.LayerNorm(512),nn.GELU(),nn.Linear(512,256))
  self.context=mlp(704,512,512)
  self.generator=mlp(448,512,128)
  self.compare=mlp(1024,256,2)
  self.mix=nn.Sequential(nn.Conv2d(128,128,3,padding=1,groups=8),nn.GELU(),nn.Conv2d(128,128,1))
def model(key='A'):
 if key=='A':return frozen()
 d=torch.load(M/'B.pt',map_location='cuda',weights_only=True)
 b=NSMB().cuda();b.load_state_dict(d['net'])
 assert digest(b)==d['sha']
 return b.eval().requires_grad_(False)
def centers(key,m):
 f=Path('runs/tree/centers.pt')if key=='A'else M/'Bcenters.pt'
 d=torch.load(f,map_location='cuda',weights_only=True)
 assert d['sha']==digest(m)
 return d
def train_b(steps=3500):
 torch.manual_seed(9237);X,A,I=make();V,B,_=make(ids=range(40,45))
 b=NSMB().cuda();count=sum(p.numel()for p in b.parameters())
 opt=torch.optim.AdamW(b.parameters(),lr=.00042,weight_decay=.01,fused=True)
 scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,.00042,total_steps=steps,pct_start=.07)
 best=float('inf');history=[];start=time.time()
 for j in range(steps):
  b.train();ii=torch.randint(len(X),(12,),device='cuda');x=X[ii];a=A[ii]
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   p=b(x[:,:3],a)[0];err=(p-x[:,3:]).square().mean((2,3))
   loss=err[:,-1].mean()+.25*err[:,:-1].mean()
  loss.backward();nn.utils.clip_grad_norm_(b.parameters(),1.)
  opt.step();scheduler.step()
  if (j+1)%100==0 or j==0:
   val=valid(b,V,B)
   history.append(dict(step=j+1,val=val,seconds=time.time()-start))
   print(count,history[-1],flush=True)
   if val<best:
    best=val;torch.save(dict(net=b.state_dict(),sha=digest(b),size=count,step=j+1),'lab/memory/B.pt')
   dump(R/'B_train.json',history)
@torch.inference_mode()
def verify():
 m=model('B')
 torch.manual_seed(97)
 D=tree_fit(m)
 torch.save(D,M/'Bcenters.pt')
 print('trained',digest(m))
if __name__=='__main__':train_b();verify()

