"""Address refinement by anonymous response energy. No demo-level task labels or object states."""
from bank import *
import sys
class Address(nn.Module):
 def __init__(self):
  super().__init__()
  self.local=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
  self.read=nn.Sequential(nn.Conv2d(64,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,1,1))
 def forward(self,f):
  return self.read(self.local(f).transpose(1,2).reshape(len(f),64,12,12)).flatten(1)
def feats(h):return torch.cat([h[:,0],h[:,-1]],-1)
def choose(h,adr):
 return adr(feats(h)).detach().topk(32).indices
def write(m,w,adr,x,a,tag,gain=1.,mode='write',steps=3):
 p,h=centered(m,x,a);s=choose(h,adr);k=len(PHASE)
 b=repeat(fetch(h[:,-1],s),k)
 delta=w.solve(b,repeat(tag,k),torch.arange(k,device=x.device).repeat(len(x)),steps)
 addr=repeat(s,k)
 if mode=='wrong':addr=(addr+53)%144
 if mode=='scramble':delta=delta.roll(12,1)
 if mode=='off':gain=0.
 if mode=='random':
  nums=torch.arange(144,device=x.device,dtype=torch.float)[None]+s[:,:1]*997
  addr=repeat(torch.sin(nums*27.4192).topk(32).indices,k)
 out=apply(m,repeat(x,k),repeat(a,k),addr,delta,gain)
 return out.reshape(len(x),k,144,128),p,s
@torch.no_grad()
def generate(m,X,A,t,n=960):
 cache=[]
 for j in range(n//8):
  ii=torch.randint(len(X),(8,),device='cuda');x=X[ii,:3];a=A[ii]
  if j%3!=2:
   x=x[:,-1:].expand(-1,3,-1,-1).clone()
   a[:,:2]=0;a[:,:2,:,6]=-1
  phase=torch.randint(3,(len(x),),device='cuda')
  p,h=centered(m,x,a)
  # Compare item-conditioned predictions for both unlabeled options at the same sites.
  u=t[:,phase].transpose(0,1)
  q,v,*_=m(repeat(x,2),acts(repeat(a,2),u.flatten(0,1)))
  q=q[:,-1].reshape(len(x),2,144,128)
  v=v[:,-1].reshape(len(x),2,144,256)
  score=(q-p[:,None]).square().mean((1,3))
  cache.append([ii,a,torch.full_like(ii,int(j%3!=2)),phase,p.half(),feats(h).half(),q.half(),v.half(),score])
 return [torch.cat(rows)for rows in zip(*cache)]
def fit(key,nsteps=2200):
 torch.manual_seed(234);m=model(key);sha=digest(m)
 t=reference(key);X,A,I=collect('fit')
 w=SkillFlow(torch.zeros(180,device='cuda')).cuda()
 vocab=tensors(read(M/f'align_{key}.json')['nodes'])
 ids,U,static,phase,P,H,T,V,S=generate(m,X,A,t)
 print('calibration',key,S.shape,flush=True)
 adr=Address().cuda();opt=torch.optim.AdamW(adr.parameters(),lr=.0017,fused=True)
 y=(.0001+S).log();y=y-y.mean(1,keepdim=True)
 for j in range(500):
  i=torch.randint(len(y),(24,),device='cuda')
  loss=(adr(H[i].float())-y[i]).square().mean()
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 adr.requires_grad_(False).eval()
 sel=torch.cat([adr(f.float()).topk(32).indices for f in H.split(24)])
 print('energy retained',float(S.gather(1,sel).sum()/S.sum()),'n',sel.shape,flush=True)
 opt=torch.optim.AdamW(w.parameters(),lr=.00063,fused=True)
 sche=torch.optim.lr_scheduler.OneCycleLR(opt,.00063,total_steps=nsteps,pct_start=.1)
 t0=time.time();log=[]
 for j in range(nsteps):
  i=torch.randint(len(y),(24 if j<700 else 12,),device='cuda')
  code=torch.randint(2,(len(i),),device='cuda');k=phase[i]
  tag=vocab[code];sites=sel[i]
  h=fetch(H[i,:,-256:].float(),sites);target=fetch(V[i,code].float(),sites)-h
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   t1=torch.rand((len(i),1,1),device='cuda')
   flow=w.velocity(h,t1*target,tag,k,t1).float()
   fm=(flow-target).square().mean()/target.square().mean().clamp_min(1.e-7)
   if j<700:loss=fm
   else:
    delta=w.solve(h,tag,k,2)
    x=X[ids[i],:3];x=torch.where(static[i,None,None,None].bool(),x[:,-1:],x)
    pred=apply(m,x,U[i],sites,delta).float()
    q=T[i,code].float();q2=T[i,1-code].float();p=P[i].float()
    ms=lambda a,b:(a-b).square().mean((1,2))
    den=ms(p,q).clamp_min(2.e-5)
    diff=ms(pred,q)/den
    margin=(ms(pred,q)-torch.minimum(ms(pred,q2),ms(pred,p)))/den
    loss=diff.mean()+.15*fm+.5*(.28+margin).relu().mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(w.parameters(),1.);opt.step();sche.step()
  if (j+1)%200==0:
   row=dict(step=j+1,loss=loss.item(),flow=fm.item(),sec=time.time()-t0)
   log.append(row);print(key,row,flush=True)
 assert sha==digest(m)
 torch.save(dict(sha=sha,adr=adr.state_dict(),flow=w.state_dict()),M/f'refine_{key}.pt')
 dump(R/f'refine_{key}.json',log)
def ready(key):
 m=model(key);d=torch.load(M/f'refine_{key}.pt',map_location='cuda',weights_only=True)
 assert d['sha']==digest(m)
 a=Address().cuda().requires_grad_(False).eval();a.load_state_dict(d['adr'])
 w=SkillFlow(d['flow']['rank']).cuda().requires_grad_(False).eval();w.load_state_dict(d['flow'])
 return m,w,a,reference(key)
def tags(key,names):
 d=read(M/f'align_{key}.json')
 return tensors([d['nodes'][d['proposals'].index(n)] for n in names])
@torch.inference_mode()
def check(key):
 m,w,ad,t=ready(key);names=read(M/f'align_{key}.json')['proposals'];v=tags(key,names)
 rep={}
 for label in ['dev_cam','audit']:
  if label=='dev_cam':
   from guide import inputs
   X,A=inputs(tensors(np.load(M/'dev_cam_z.npy')))
  else:X,A,_=collect('audit');X=X[:,:3]
  rep[label]={}
  buf={k:[]for k in ('write','off','wrong','scramble','random')}
  for x,a in zip(X.split(6),A.split(6)):
   C=candidates(m,x,a,t);V=repeat(C,2)
   for mode in buf:
    g,p,s=write(m,w,ad,repeat(x,2),repeat(a,2),v.repeat(len(x),1,1),mode=mode)
    y,cost=decide(V,g,p)
    q=C.flatten(0,1)
    buf[mode].append(torch.stack([y.float(),(q-g).square().mean((1,2,3)),(q-p[:,None]).square().mean((1,2,3))],1).cpu().numpy())
  for mode,raw in buf.items():
   y,c0,c1=np.concatenate(raw).T
   d=dict(n=len(y),correct=int((y.reshape(-1,2)==np.arange(2)).sum()),noop=int((y==2).sum()),gain=1-float(c0.sum()/c1.sum()))
   rep[label][mode]=d;print(key,label,mode,d,flush=True)
 dump(R/f'select_{key}.json',rep)
if __name__=='__main__':
 for key in sys.argv[1]:
  if 'test'not in sys.argv:fit(key)
  check(key)

