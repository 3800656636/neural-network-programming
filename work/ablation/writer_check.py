"""Paired K3 compiler ablation. Run with the phase1 CUDA environment.
Train 0..39 only. Evaluate 45..49, one call per skill per window.
The three held-out skills are alternatives, not composed task success.
"""
from pathlib import Path
import sys,os,json,time,copy
here=Path(__file__).resolve()
base=here.parents[1]/'phase1'
out=here.parents[2]/'outputs'/'神经网络编程'/'补充消融'/'writer'
out.mkdir(exist_ok=True,parents=True)
os.chdir(base)
sys.path[:0]=[str(base/'final'),str(base/'lab'),str(base)]
import wordflow as wf
from wordflow import torch,nn,np,SkillFlow,fetch,feats,acts,repeat,match,apply,centered
from machine import Program
T0=time.perf_counter()
def log(*z):
 print(round(time.perf_counter()-T0,1),*z,flush=True)
def save(n,d):
 (out/(n+'.json')).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8')
tasks=('cup','pan','stove')
steps=2450
seeds=(904,1904,2904)
K=3
torch.manual_seed(904)
m,archive,adr,vocab,t=wf.loadflow()
sha=wf.digest(m)
log(torch.cuda.get_device_name(),sha)
def neutral_cache(x,a):
 # Capture ONLY the frozen, pre-write part of the final transition.
 last={}
 def hook(mod,args):
  last[mod]=args[0]
 handles=[mod.register_forward_pre_hook(hook) for mod in (m.compare,m.generator)]
 try: p,h=centered(m,x,a)
 finally:
  for f in handles:f.remove()
 return p,h,(last[m.compare],last[m.generator][...,256:])
def last_step(cache,sites,delta):
 row,aux=cache
 ctx,prev,raw=row.split([512,256,256],dim=-1)
 edit=delta.new_zeros(len(delta),144,256).scatter_add_(1,sites[...,None].expand_as(delta),delta)
 # autocast promotes the concatenated row to fp32, but the original
 # writer acts on the native output before torch.cat promotes it.
 if torch.is_autocast_enabled():raw=raw.to(torch.get_autocast_gpu_dtype())
 prop=raw+edit.to(raw.dtype)
 gate=m.compare(torch.cat((ctx,prev,prop),-1)).softmax(-1)
 prev=prev*gate[...,:1]+prop*gate[...,1:]
 gen=m.generator(torch.cat((prev,aux),-1))
 d=(gen+m.mix(gen.transpose(1,2).reshape(len(delta),128,12,12)).flatten(2).transpose(1,2))*m.scale.exp()
 return aux[...,:128]+d
@torch.no_grad()
def train_data():
 X,A,_=wf.make(tasks)
 ids,U,static,phase,P0,H,T,V,_=wf.probe(m,X,A,t)
 sel=torch.cat([adr(f.float()).topk(32).indices for f in H.split(24)])
 h=fetch(H[:,:,-256:].float(),sel)
 target=V.gather(2,sel[:,None,:,None].expand(-1,K,-1,256)).float()-h[:,None]
 state=[]
 for i in torch.arange(len(ids),device='cuda').split(12):
  x=X[ids[i],:3];x=torch.where(static[i,None,None,None].bool(),x[:,-1:],x)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   _,_,r=neutral_cache(x,U[i]);state.append(r)
   if not len(state)%25 or len(state)==1:
    ref=apply(m,x,U[i],sel[i],target[i,0])
    y=last_step(r,sel[i],target[i,0])
    assert torch.allclose(y,ref,rtol=1e-5,atol=2e-6),float((y-ref).abs().max())
 log('train',len(ids),'probes. Cached last-step check passed.')
 return h,target,phase,P0,T,sel,[torch.cat(v)for v in zip(*state)]
@torch.no_grad()
def test_data():
 X,A,I=wf.make(tasks,range(45,50))
 data=[]
 for x,a in zip(X.split(6),A.split(6)):
  x=x[:,:3]
  p,h,cach=neutral_cache(x,a)
  s=adr(feats(h)).topk(32).indices
  b=fetch(h[:,-1],s)
  C=wf.candidates(m,x,a,t)
  if not len(data):
   delta=archive.solve(b,vocab[:1].expand(len(x),-1,-1),torch.zeros(len(x),device='cuda',dtype=torch.long))
   y=last_step(cach,s,delta)
   ref=apply(m,x,a,s,delta)
   assert torch.allclose(y,ref,rtol=1e-5,atol=2e-6),float((y-ref).abs().max())
  data.append((p,b,s,*cach,C))
 return [torch.cat(v)for v in zip(*data)],I
@torch.no_grad()
def evaluate(label,w,solver=3):
 p,b,s,r,aux,C=test
 batches=[]
 for ix in torch.arange(len(p),device='cuda').split(8):
  n=len(ix)
  z=torch.arange(K,device='cuda').repeat_interleave(3).repeat(n)
  k=torch.arange(3,device='cuda').repeat(n*K)
  h=repeat(b[ix],K*3)
  if isinstance(w,torch.Tensor):delta=w[z,k]
  elif w is None:delta=torch.zeros_like(h)
  else:delta=w.solve(h,vocab[z],k,solver)
  goal=last_step([repeat(v[ix],K*3)for v in (r,aux)],repeat(s[ix],K*3),delta).reshape(n*K,3,144,128)
  choice,cost,_=match(repeat(C[ix],K),goal,repeat(p[ix],K))
  true=C[ix].reshape(n*K,3,144,128)
  den=(true-repeat(p[ix],K)[:,None]).square().mean((1,2,3)).clamp_min(2.e-5)
  err=(true-goal).square().mean((1,2,3))/den
  batches.append(torch.stack((choice,err),1).reshape(n,K,2).cpu().numpy())
 raw=np.concatenate(batches)
 val=raw[:,:,0].astype(int)
 y=val==np.arange(K)[None,:]
 score=dict(n=y.size,correct=int(y.sum()),per_skill=y.sum(0).tolist(),abstain=int((val==K).sum()),normalized_mse=float(raw[:,:,1].mean()),all_three=int(y.all(1).sum()))
 np.savez_compressed(out/(label+'.npz'),index=index,chosen=val,error=raw[:,:,1])
 log(label,score);scores[label]=score
 save('scores',scores)
def fit(seed,mode):
 h,target,phase,P0,T,sel,cache=train
 torch.manual_seed(seed)
 w=SkillFlow(torch.zeros(1,device='cuda')).cuda()
 opt=torch.optim.AdamW(w.parameters(),lr=.00065,fused=True)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,.00065,total_steps=steps,pct_start=.1)
 for j in range(steps):
  i=torch.randint(len(h),(24 if j<700 else 12,),device='cuda')
  code=torch.randint(K,(len(i),),device='cuda');k=phase[i];tag=vocab[code];sites=sel[i]
  x=h[i];y=target[i,code]
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   t1=torch.rand((len(i),1,1),device='cuda')
   if mode=='direct':t1=torch.zeros_like(t1)
   v=w.velocity(x,t1*y,tag,k,t1).float()
   fm=(v-y).square().mean()/y.square().mean().clamp_min(1.e-7)
   loss=fm
   if j>=700:
    delta=v if mode=='direct' else w.solve(x,tag,k,2)
    pred=last_step([c[i] for c in cache],sites,delta).float()
    q=T[i,code].float();p=P0[i].float();q2=T[i,(code+1+j%2)%K].float()
    ms=lambda a,b:(a-b).square().mean((1,2))
    den=ms(p,q).clamp_min(2.e-5)
    margin=(ms(pred,q)-torch.minimum(ms(pred,q2),ms(pred,p)))/den
    loss=(ms(pred,q)/den).mean()+.15*fm+.6*(.29+margin).relu().mean()
  loss.backward();nn.utils.clip_grad_norm_(w.parameters(),1.);opt.step();sched.step()
  if j in [0,699,1200,1850,steps-1]:log(seed,mode,j,float(loss.detach()))
 assert wf.digest(m)==sha
 return w.eval().requires_grad_(False)
if __name__=='__main__':
 save('plan',dict(sha=sha,train=[0,39],test=[45,49],seeds=seeds,steps=steps,primary='correct calls on 3 candidate skills plus idle',secondary='normalized error vs candidate forecast; relative to no write',cache='only frozen inputs before final write',adr='archived frozen',architecture='same SkillFlow, direct sees fixed zero state and clock; same minibatch sequence',decoding='original decision.match'))
 scores={}
 train=train_data()
 torch.cuda.empty_cache()
 test,index=test_data()
 log('test',len(index),'windows',torch.cuda.memory_allocated()/1e9)
 evaluate('archived',archive)
 evaluate('archived_one_step',archive,1)
 evaluate('no_write',None)
 h,targets,phase,*_=train
 table=torch.stack([targets[phase==k].mean(0) for k in range(3)],1)
 evaluate('template',table)
 for seed in seeds:
  for mode in ['direct','flow']:
   w=fit(seed,mode)
   evaluate(mode+str(seed),w,1 if mode=='direct' else 3)
 log('complete')
