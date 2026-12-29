"""Additional predictive world model with 16 native binary latent variables. No holding labels."""
from u_net import *
import u_net
from qdata import Q,seal
import sys
def straight_through(v):
 p=torch.tanh(v)
 h=(v>0).float()*2-1
 return h+(p-p.detach())
class QNet(UModel):
 def forward(self,z,write=None,details=False):
  B=len(z);u=self.noaction.expand(B,-1,144,-1)
  old=self.observe(torch.cat((z[:,:-1],z[:,1:]-z[:,:-1],u[:,:-1]),-1))
  x=z[:,-1];hist=self.memory(old.transpose(1,2).flatten(-2))
  slots=(hist@self.queries.T/16).softmax(-1)
  bank=slots.transpose(1,2)@hist/slots.sum(1).unsqueeze(-1).clamp_min(.0001)
  ctx=self.context(torch.cat((x+self.pos,hist,slots@bank,u[:,-1]),-1))
  prev=torch.zeros_like(hist);d=torch.zeros_like(x);b=x.new_zeros((B,16))
  rho=.10+.40*self.rate.sigmoid()
  vis=[];states=[];sense=[];logit=[]
  for k in range(5):
   tick=self.step[k].expand(B,144,64)
   prop=self.make(torch.cat((ctx,prev,d,tick),-1))
   gate=self.compare(torch.cat((ctx,prev,prop),-1)).softmax(-1)
   prev=prev*gate[...,:1]+prop*gate[...,1:]
   key,value=self.observe_u(prev).float().chunk(2,-1)
   # The logits never reach either prediction head. The binary memory is the only global feedback.
   w=(key.softmax(1)*value).sum(1)
   state=rho*b+(1-rho)*w
   b=straight_through(state)
   if write is not None:b=write(k,b)
   states.append(b);logit.append(state);sense.append(self.sensor(b))
   prev=prev+self.feed(b)[:,None]
   delta=self.generator(torch.cat((prev,x,u[:,-1]),-1))
   d=(delta+self.mix(delta.transpose(1,2).reshape(B,128,12,12)).flatten(2).transpose(1,2))*self.scale.exp()
   vis.append(x+d)
  o=torch.stack(vis,1),torch.stack(sense,1).float(),torch.stack(states,1)
  if details:return *o,torch.stack(logit,1)
  return o
def loadq():
 p=torch.load(M/'q.pt',weights_only=True,map_location='cuda')
 m=QNet().cuda();m.load_state_dict(p['net'])
 assert digest(m)==p['sha']
 return m.eval().requires_grad_(False)
def lock():
 files=[P/'q.md',P/'qdata.json',P/'lock_q_images.json',P/'lock_circuit_pred.json',P/'lock_u_method.json',
  P/'wrist.json',M/'u.pt',M/'u_rule.json',M/'circuit.pt',P/'lock_u_design.json',
  *[Path('final')/(p+'.py')for p in ['qdata','qnet','q_read','qscore','u_net','u_data','u_read','circuit_read','circuit_score','paired','score_w']]]
 for k in ['u_method','circuit_pred','q_images']:
  for p,q in read(P/f'lock_{k}.json').items():assert sha(Path(p))==q,p
 seal('q_method',files)
def train(n=8500):
 lock()
 assert not (P/'lock_q_pred.json').exists() and not (P/'lock_q_trained.json').exists()
 torch.manual_seed(568133)
 fit=cache('train');dev=cache('valid')
 print('train windows',len(fit[2]),len(dev[2]),len(fit[3]),flush=True)
 m=QNet().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.00037,weight_decay=.015,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00037,total_steps=n,pct_start=.09)
 best=float('inf');log=[];t=time.time()
 for k in range(1,n+1):
  m.train();x,target=sample(fit)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):loss=loss_fn(m(x),target).mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();sched.step()
  if k==1 or k==100 or k%500==0 or k==n:
   entry=dict(step=k,**test(m,dev),seconds=time.time()-t)
   print('step',k,round(entry['visual'],5),round(entry['mae'],5),round(entry['z_corr'],4),round(entry['seconds'],1),flush=True)
   assert np.isfinite(entry['loss'])
   log.append(entry);save(R/'q_training.json',log)
   if entry['loss']<best:
    best=entry['loss'];tmp=M/'q_temp.pt'
    torch.save(dict(net=m.state_dict(),sha=digest(m),chosen=entry),tmp);tmp.replace(M/'q.pt')
 del fit,dev,m,x,target,opt,sched
 gc.collect();torch.cuda.empty_cache()
 w=loadq();d=cache('forecast')
 r=dict(sha=digest(w),parameters=sum(p.numel()for p in w.parameters()),**test(w,d,True))
 print('forecast',r,flush=True)
 save(R/'q_forecast.json',r)
 seal('q_trained',[P/'lock_q_method.json',R/'q_training.json',R/'q_forecast.json',M/'q.pt'])
@torch.inference_mode()
def encode_q():
 f=Q/'x.npz'
 if f.exists():
  with np.load(f)as d:assert d['x'].shape==(200,7,144,128)
  return
 net=encoder();pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 c=[]
 for i,row in enumerate(read(P/'qdata.json')['blind']):
  assert i==row['num']
  with np.load(Q/'hand'/f'{i}.npz')as d:v=d['rgb']
  c.append(project(batch(net,v.reshape(7,2,*v.shape[-3:])),pca).half().cpu().numpy())
  if (i+1)%50==0:print('blind features',i+1,flush=True)
 tmp=Q/'temp.npz';np.savez(tmp,x=np.stack(c));tmp.replace(f)
def sealblind():
 lock()
 for k in ('q_trained','q_pred'):
  for p,v in read(P/f'lock_{k}.json').items():assert sha(Path(p))==v,p
 seal('q_blind',[P/'q_blind.tsv'])
if __name__=='__main__':
 for arg in sys.argv[1:]:{'lock':lock,'train':train,'encode':encode_q,'blind':sealblind}[arg]()

