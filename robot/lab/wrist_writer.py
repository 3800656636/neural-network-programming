"""Camera adaptation without updating the world model.
Estimate conditional directions for three self-observed motor axes. On the calibration set only,
use the VJP of the frozen forecast to estimate how a set of 32 proposition edits would change the
observational error. The proposals are computed BEFORE the observed successor arrives.
At test time run real positive and negative writes, no VJP, motor input, pose, or task label.
"""
from multiview import *
import math
def batches(episodes):
 for i in episodes:
  with np.load(feature_path('wrist',i))as f:Z=tensors(f['x'])
  for start in range(0,len(Z)-3,16):
   t=torch.arange(start,min(start+16,len(Z)-3),device=Z.device)
   x=Z[t[:,None]+torch.arange(3,device=Z.device)];y=Z[t+3]
   a=x.new_zeros(len(t),3,4,7);a[:,:,:,6]=.5
   yield i,start,x,y,a
def history(m,x,a,grad):
 save=[]
 def hook(k,v):
  if k!=4:return v
  s=v.detach().requires_grad_(grad)
  save.append(s);return s
 p=m(x,a,hook)[0][:,-1]
 return p,save[0]
class Directions(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.d=d
  self.reduce=nn.Sequential(nn.LayerNorm(256+(256 if d==256 else 0)),nn.Linear(256+(256 if d==256 else 0),64),nn.SiLU())
  self.spatial=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,96,3,padding=1),nn.GroupNorm(8,96),nn.SiLU())
  self.last=nn.Linear(96,3*d)
 def forward(self,F0):
  h=self.reduce(F0).transpose(1,2).reshape(len(F0),64,12,12)
  t=self.spatial(h).flatten(2).transpose(1,2)
  v=self.last(t).reshape(len(F0),144,3,self.d)
  return v
def feat(x,h,internal):
 parts=[x[:,-1],x[:,-1]-x[:,-2]]
 if internal:parts.append(h)
 return torch.cat(parts,-1)
def sparse(v,n):
 a=v.float().square().mean((2,3)).topk(n).indices
 d=v.gather(1,a[...,None,None].expand(-1,-1,3,v.shape[-1]))
 return a,d.float()
def match_score(v,g):
 return (v*g[:,:,None]).sum((1,3))/math.sqrt(v.shape[1]*v.shape[-1])
def grad_data(m,internal,episodes):
 rows=[];old=-1
 for i,j,x,y,a in batches(episodes):
  if old!=i:
   with np.load(L/f'real/ep{i}.npz')as f:cmd=tensors(f['a'][2:,:,:3].mean(1))
   old=i
  if internal:
   p,h=history(m,x,a,True)
   G=torch.autograd.grad(p,h,grad_outputs=y-p.detach())[0]
  else:h=None;G=y-x[:,-1]
  # No successor enters F0. The derivative G is used exclusively in the training loss.
  F0=feat(x,h,internal).detach()
  rows.append((F0.half(),G.detach().half(),cmd[j:j+len(x)]))
 return [torch.cat(q)for q in zip(*rows)]
@torch.no_grad()
def eval_dev(net,valid,scale):
 V,G,C=valid;ests=[]
 for z,r in zip(V.split(24),G.split(24)):
  where,v=sparse(net(z.float()),32)
  ests.append(match_score(v,fetch(r.float(),where)/scale))
 pred=torch.cat(ests)
 mask=C.abs()>.06
 sign=((pred>0)==(C>0))
 return float(sign[mask].float().mean())
def train(m,internal):
 torch.manual_seed(243704 if internal else 3821)
 pattern='native'if internal else 'direct'
 t=time.time()
 V,G,C=grad_data(m,internal,range(60));dev=grad_data(m,internal,range(60,70))
 scale=G.float().square().mean().sqrt().clamp_min(1.e-7)
 print('fit',pattern,V.shape,dev[0].shape,'scale',scale.item(),round(time.time()-t,1),flush=True)
 net=Directions(G.shape[-1]).cuda();nsteps=1250
 opt=torch.optim.AdamW(net.parameters(),lr=.0015,fused=True,weight_decay=.02)
 sch=torch.optim.lr_scheduler.OneCycleLR(opt,.0015,total_steps=nsteps,pct_start=.15)
 log=[];best=-1
 for it in range(nsteps):
  idx=torch.randint(len(V),(20,),device='cuda')
  x=V[idx].float();g=G[idx].float()/scale;y=C[idx]
  with torch.autocast('cuda',dtype=torch.bfloat16):u=net(x)
  where,v=sparse(u,144 if it<250 else 32)
  out=match_score(v,fetch(g,where))
  # Self-supervise on the SIGN of experienced motor commands, never measured position labels.
  weight=(y.abs()/.20).clamp(0,1)
  loss=(F.softplus(-out*y.sign())*weight).mean()+.002*out.square().mean()+.002*u.float().square().mean()
  opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.0)
  opt.step();sch.step()
  if (it+1)%100==0 or it==nsteps-1:
   val=eval_dev(net,dev,scale)
   rec=dict(step=it+1,accuracy=val,loss=float(loss.detach()),seconds=time.time()-t)
   log.append(rec)
   print(pattern,it+1,round(val,3),round(time.time()-t,2),flush=True)
   if val>best:
    best=val;torch.save(dict(sha=digest(m),n=len(V),dev=len(dev[0]),params=sum(p.numel()for p in net.parameters()),scale=scale,state=net.state_dict(),selection=rec),M/f'wrist_{pattern}.pt')
 dump(R/f'wrist_{pattern}_train.json',log)
def reader(m,internal):
 pattern='native'if internal else 'direct'
 f=torch.load(M/f'wrist_{pattern}.pt',map_location='cuda',weights_only=True)
 assert f['sha']==digest(m)
 net=Directions(256 if internal else 128).cuda().eval().requires_grad_(False)
 net.load_state_dict(f['state'])
 dump(R/f'wrist_{pattern}_fit.json',{k:f[k]for k in ['n','dev','params','selection','sha']})
 return net
@torch.inference_mode()
def assess(m):
 decode=reader(m,True);direct=reader(m,False);rows=[]
 for i,j,x,y,a in batches(range(80,100)):
  p,h=history(m,x,a,False)
  s,t=sparse(decode(feat(x,h,True)),32)
  r,v=sparse(direct(feat(x,h,False)),32)
  t=.12*t/t.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(1.e-6)
  # All six (+/-) programs are generated from the past alone. The counterfactual cost is assessed post-observation.
  cols=[]
  for wrong in (0,53):
   scores=[]
   for l in range(3):
    q=apply(m,x,a,s,t[:,:,l],off=wrong)
    u=apply(m,x,a,s,-t[:,:,l],off=wrong)
    # Compare the two real counterfactual outputs. Normalize only by a positive magnitude.
    scores.append((diff(u,y)-diff(q,y))/diff(q,u).sqrt().clamp_min(1.e-7))
   cols.append(torch.stack(scores,1))
  cols.append(match_score(v,fetch(y-x[:,-1],r)))
  cols.append(match_score(v,fetch(y-x[:,-1],(r+53)%144)))
  a0=torch.cat(cols,1).cpu().numpy()
  rows.append(np.c_[np.full(len(x),i),np.arange(j,j+len(x)),a0])
 arr=np.vstack(rows)
 assert arr.shape==(2105,14)and np.isfinite(arr).all()
 np.save(R/'wrist_pred.npy',arr)
 print('completed frozen replay',arr.shape,flush=True)
if __name__=='__main__':
 m=real_model();orig=digest(m)
 if 'eval'not in sys.argv:
  for flag in [True,False]:
   train(m,flag)
   torch.cuda.empty_cache()
 assess(m)
 assert orig==digest(m)
