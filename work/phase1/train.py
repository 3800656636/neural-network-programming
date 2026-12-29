from machine import *
from pathlib import Path
import numpy as np,time,sys,hashlib,json
torch.set_num_threads(3)
def tensors(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def get(task,i):
 with np.load(f'data/{task}_z/{i}.pca.npz')as f:
  return tensors(f['x']),tensors(f['a'])
def make(tasks=('bowl','close'),ids=range(40)):
 x=[];actions=[];info=[]
 for t,task in enumerate(tasks):
  for i in ids:
   z,a=get(task,i)
   x.append(z.unfold(0,4,1).movedim(-1,1));actions.append(a.unfold(0,3,1).movedim(-1,1))
   info.extend((t,i,j)for j in range(len(a)-2))
 return torch.cat(x),torch.cat(actions),np.array(info)
def digest(net):
 h=hashlib.sha256()
 for v in net.state_dict().values():h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def load():
 d=torch.load('weights/nsm.pt',weights_only=True,map_location='cuda')
 m=NSM().cuda().requires_grad_(False).eval();m.load_state_dict(d['net'])
 assert d['sha']==digest(m)
 return m
@torch.no_grad()
def valid(m,X,A):
 m.eval();res=[]
 with torch.autocast('cuda',dtype=torch.bfloat16):
  for x,a in zip(X.split(16),A.split(16)):
   p=m(x[:,:3],a)[0][:,-1]
   res.append((p-x[:,3]).square().mean((1,2)))
 return torch.cat(res).mean().item()
def train(n=1100):
 torch.manual_seed(416)
 X,A,_=make();V,B,_=make(ids=range(40,45));m=NSM().cuda()
 count=sum(p.numel()for p in m.parameters())
 base=float((V[:,3]-V[:,2]).square().mean())
 print(X.shape,V.shape,count,'hold',base,flush=True)
 opt=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.01,fused=True)
 scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,.0004,total_steps=n,pct_start=.09)
 t=time.time();best=float('inf');logs=[]
 for j in range(n):
  m.train();idx=torch.randint(len(X),(12,),device='cuda')
  x=X[idx];a=A[idx]
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   p,v,g,s=m(x[:,:3],a)
   error=(p-x[:,3:]).square().mean((2,3))
   # Supervise exclusively from future embeddings. Discount early rounds.
   loss=error[:,-1].mean()+.25*error[:,:-1].mean()
  loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.step();scheduler.step()
  if j in (0,19) or (j+1)%100==0 or j==n-1:
   val=valid(m,V,B);r=dict(step=j+1,train=float(loss.detach()),val=val,relative=1.-val/base,seconds=round(time.time()-t,1),peakMB=torch.cuda.max_memory_allocated()//1000000)
   logs.append(r);print(r,flush=True)
   if val<best:
    best=val
    torch.save(dict(net=m.state_dict(),sha=digest(m),cfg=r,params=count),'weights/nsm.pt')
   Path('runs/train.json').write_text(json.dumps(logs,indent=2))
if __name__=='__main__':train(int(sys.argv[1])if len(sys.argv)>1 else 1100)

