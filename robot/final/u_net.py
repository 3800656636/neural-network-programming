"""Visual prediction of future wrist appearance and body measurements.
Coordinates & actions are never inputs. No object or event labels. Code frozen before blind prediction.
"""
from u_data import *
from base import torch,tensors,digest
from models import NSMB
from machine import nn,mlp
from wrist_net import fitplan,paths,encode as _unused
from encode import encoder,batch
from prepare import project
import gc
class UModel(NSMB):
 def __init__(self):
  super().__init__()
  del self.action
  self.noaction=nn.Parameter(torch.randn(1,3,1,64)*.02)
  self.observe_u=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,96),nn.GELU(),nn.Linear(96,32))
  self.rate=nn.Parameter(torch.zeros(16))
  self.feed=nn.Linear(16,256,bias=False)
  self.sensor=nn.Linear(16,7)
 def forward(self,z,write=None):
  B=len(z);u=self.noaction.expand(B,-1,144,-1)
  old=self.observe(torch.cat((z[:,:-1],z[:,1:]-z[:,:-1],u[:,:-1]),-1))
  x=z[:,-1];hist=self.memory(old.transpose(1,2).flatten(-2))
  slots=(hist@self.queries.T/16).softmax(-1)
  bank=slots.transpose(1,2)@hist/slots.sum(1).unsqueeze(-1).clamp_min(.0001)
  ctx=self.context(torch.cat((x+self.pos,hist,slots@bank,u[:,-1]),-1))
  prev=torch.zeros_like(hist);d=torch.zeros_like(x);b=x.new_zeros((B,16))
  rho=.25+.5*self.rate.sigmoid()
  vis=[];states=[];sense=[]
  for k in range(5):
   tick=self.step[k].expand(B,144,64)
   prop=self.make(torch.cat((ctx,prev,d,tick),-1))
   gate=self.compare(torch.cat((ctx,prev,prop),-1)).softmax(-1)
   prev=prev*gate[...,:1]+prop*gate[...,1:]
   # Sixteen learned spatial queries, with independent weights for each visual token.
   key,value=self.observe_u(prev).float().chunk(2,-1)
   reading=(key.softmax(1)*value).sum(1).tanh()
   b=rho*b+(1-rho)*reading
   if write is not None:b=write(k,b)
   states.append(b);sense.append(self.sensor(b))
   prev=prev+self.feed(b)[:,None]
   delta=self.generator(torch.cat((prev,x,u[:,-1]),-1))
   d=(delta+self.mix(delta.transpose(1,2).reshape(B,128,12,12)).flatten(2).transpose(1,2))*self.scale.exp()
   vis.append(x+d)
  return torch.stack(vis,1),torch.stack(sense,1).float(),torch.stack(states,1)
def write4(j,v):
 def f(k,x):
  if k!=3:return x
  a=x.clone();a[:,j]=v
  return a
 return f
def body(y,idx):
 first=y[idx[:,0]];later=y[idx[:,-1]]
 raw=later[:,:6]-first[:,:6]
 a=raw[:,3:]
 return torch.cat((raw[:,:3]/.13,torch.atan2(torch.sin(a),torch.cos(a))/.55,(later[:,6:7]-.5)/.44),1)
def loss_fn(q,truth):
 vis,estimate,_=q;x,y=truth
 a=(vis-x[:,None]).square().mean((2,3))
 b=torch.nn.functional.smooth_l1_loss(estimate,y[:,None].expand_as(estimate),beta=.5,reduction='none').mean(2)
 e=a+.32*b
 return e[:,-1]+.25*e[:,:-1].mean(1)
def cache(split):
 rows=[r for r in fitplan()['episodes']if r['split']==split]
 n=sum(len(range(1,r['n'],4))for r in rows)
 _,(_,_,S,G,_,_)=metadata()
 x=torch.empty((n,144,128),device='cuda',dtype=torch.float16)
 y=torch.empty((n,7),device='cuda',dtype=torch.float32)
 ptr=0;starts=[];offsets={}
 for row in rows:
  with np.load(paths(row))as d:z=d['x']
  count=len(z)
  xx=np.arange(1,row['n'],4)+row['offset']
  assert len(xx)==count
  x[ptr:ptr+count].copy_(torch.from_numpy(z))
  y[ptr:ptr+count].copy_(torch.from_numpy(np.c_[S[xx],G[xx]]))
  starts.extend([[t,ptr]for t in range(ptr+2,ptr+count-1)])
  offsets[row['ep']]=(ptr,count)
  ptr+=count
 assert ptr==n and torch.isfinite(y).all()
 events=[];after=[]
 if split=='train':
  for e in fitplan()['events']:
   a,k=offsets[e['ep']]
   ref=a+(e['pre']-1)//4
   t=a+(e['t']-1)//4
   j=a+(clamp4(e['n'],e['end']+12)-1)//4
   assert a<=ref<t-1 and t+1<j<a+k
   events.append([ref,t-1,t,t+1]);after.append([ref,j-1,j])
 ls=lambda v:torch.tensor(v,device='cuda',dtype=torch.int64)
 return x,y,ls(starts),ls(events),ls(after)
def sample(table):
 x,y,t,ev,_=table
 gather=lambda a,b:a[torch.randint(len(a),(b,),device='cuda')]
 loc=gather(t,12);end=loc[:,0]
 shift=torch.randint(2,34,(len(end),),device='cuda')
 ref=torch.maximum(end-shift,loc[:,1])
 ix=torch.cat((torch.stack([ref,end-1,end,end+1],1),gather(ev,4)))
 z=x[ix].float()
 return z[:,:3],(z[:,-1],body(y,ix))
@torch.inference_mode()
def test(m,d,full=False):
 m.eval()
 X,Y,c,*_=d
 out=[];truth=[];pred=[];more=[]
 for a in c.split(14):
  t=a[:,0];lag=(t*23+3)%32+2
  idx=torch.stack((torch.maximum(t-lag,a[:,1]),t-1,t,t+1),1)
  x=X[idx].float();y=body(Y,idx);obs=x[:,:3]
  q=m(obs);p=q[1][:,-1];truth.append(y);pred.append(p)
  ve=lambda v:(v-x[:,3]).square().mean((1,2))
  z=[loss_fn(q,(x[:,3],y)),ve(q[0][:,-1]),ve(x[:,2])]
  if full:
   no=obs.clone();no[:,0]=no[:,1]
   v=m(no)
   z.extend([ve(v[0][:,-1]),((v[1][:,-1]-y).abs()).mean(1)])
  out.append(torch.stack(z,1))
 base=torch.cat(out).mean(0)
 report={k:float(v)for k,v in zip(['loss','visual','copy','short_visual','short_mae'],base)}
 pred=torch.cat(pred);truth=torch.cat(truth)
 report.update(count=len(pred),mae=float((pred-truth).abs().mean()),mae_by_axis=(pred-truth).abs().mean(0).tolist(),
   constant_median_mae=(truth-truth.median(0).values).abs().mean(0).tolist(),z_corr=float(torch.corrcoef(torch.stack((pred[:,2],truth[:,2])))[0,1]))
 return report
def loadu():
 w=torch.load(M/'u.pt',map_location='cuda',weights_only=True)
 m=UModel().cuda()
 m.load_state_dict(w['net']);assert digest(m)==w['sha']
 return m.eval().requires_grad_(False)
def train(n=8500):
 assert not (P/'lock_u_prediction.json').exists()
 torch.manual_seed(568133)
 trainset=cache('train');valid=cache('valid')
 print('windows',len(trainset[2]),len(valid[2]),'closures',len(trainset[3]),flush=True)
 m=UModel().cuda()
 opt=torch.optim.AdamW(m.parameters(),lr=.00037,weight_decay=.015,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00037,total_steps=n,pct_start=.09)
 best=float('inf');log=[];t=time.time()
 for k in range(1,n+1):
  m.train();x,target=sample(trainset)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):loss=loss_fn(m(x),target).mean()
  loss.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
  opt.step();sched.step()
  if k==1 or k==100 or k%500==0 or k==n:
   entry=dict(step=k,**test(m,valid),seconds=time.time()-t)
   print('step',k,round(entry['visual'],4),round(entry['mae'],4),round(entry['z_corr'],3),round(entry['seconds'],1),flush=True)
   assert np.isfinite(entry['loss'])
   log.append(entry);save(R/'u_training.json',log)
   if entry['loss']<best:
    best=entry['loss'];tmp=M/'u_temp.pt'
    torch.save(dict(net=m.state_dict(),sha=digest(m),chosen=entry),tmp);tmp.replace(M/'u.pt')
 del trainset,valid,m,x,target,opt,sched
 gc.collect();torch.cuda.empty_cache()
 w=loadu();d=cache('forecast')
 r=dict(sha=digest(w),parameters=sum(p.numel()for p in w.parameters()),**test(w,d,True))
 print('forecast',r,flush=True);save(R/'u_forecast.json',r)
@torch.inference_mode()
def encode_u():
 f=U/'holdout.npz'
 if f.exists():
  with np.load(f)as d:assert d['x'].shape==(200,7,144,128)
  return
 net=encoder()
 pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 c=[]
 for i,r in enumerate(read(P/'u_split.json')['blind']):
  with np.load(U/'hand'/f"{i}.npz")as d:v=d['rgb']
  c.append(project(batch(net,v.reshape(7,2,*v.shape[-3:])),pca).half().cpu().numpy())
  if (i+1)%40==0:print('holdout',i+1,flush=True)
 tmp=U/'unlabelled_temp.npz';np.savez(tmp,x=np.stack(c));tmp.replace(f)
if __name__=='__main__':
 for k in sys.argv[1:]:
  {'train':train,'encode':encode_u}[k]()
