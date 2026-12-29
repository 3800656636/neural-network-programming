from d6train import *
from tick import load_machine,execute,inputfeat,split,one
from d6score import measure
class Soft(Factors):
 def forward(self,s,t,p,c):
  v=self.guard(cat(obsfeat(s),one(t[:,0],5)))
  q=v.softmax(1) if self.training else one(v.argmax(1),3)
  ac=self.choose(cat(q,one(t[:,1],5),one(t[:,2],5)))
  flow=self.flow(cat(q,one(t[:,3],2),one(t[:,4]-1,5),one(p,8),one(c,5)))
  return cat(v,ac,flow)
class Direct(nn.Module):
 def __init__(self):
  super().__init__()
  self.net=block(63,128,51)
 def forward(self,st,t,p,c):return self.net(inputfeat(st,t,p,c))
def config(mode):
 return Soft() if mode.startswith('soft') else (Joint() if mode=='flat' else Direct())
def train_alt(seed,tag):
 frozen=load_machine(seed)
 n=65536
 st,t,pc,c,q,a,p2,c2,y=atomic(n,seed+2001)
 after=frozen['body'].code(st,torch.ones_like(st))
 for mode in ['soft','softNoGuard','flat','bypass','post']:
  dst=Path(f'models/{tag}_{mode}_{seed}.pt')
  if dst.exists():continue
  torch.manual_seed(seed+43000)
  m=config(mode)
  status=after if mode=='post' else st
  outs=[q,a,p2,c2,(q==2).long()];sz=[3,5,8,5,2]
  if mode in ('bypass','post'):outs.extend([y//4,y%4]);sz.extend([24,4])
  def loss(i):
   raw=m(status[i],t[i],pc[i],c[i]);wanted=[o[i] for o in outs]
   return cel(raw[:,3:],wanted[1:],sz[1:]) if mode in ['softNoGuard','flat'] else cel(raw,wanted,sz)
  value=train(m,loss,2000,n,256,seed+1003)
  torch.save(m.state_dict(),dst)
  print(seed,mode,npar(m),value,flush=True)
def task(n=16384):
 rng=np.random.default_rng(761291)
 tape=programs(n,801431,rng.integers(2,8,n))
 init=rng.integers(0,96,n)
 im=emit(tk(init),801449)
 ref,steps=simulate(init,tape)
 return tape,im,init,ref,steps
@torch.inference_mode()
def evaluate(m,mode,data,seed,alt=None):
 # Evaluate whole-execution success, first disagreement and failure stage. Drop failed rows early.
 tape,im,initial,ref,steps=data
 n=len(initial);tp=tk(tape)
 s=m['eye'].code(im);s0=s.clone()
 body=m['body'];ctr=m['fact']
 if mode=='randomCore':body=Body().eval();ctr=Factors().eval()
 if mode=='scramble':
  from copy import deepcopy
  body=deepcopy(body)
  body.net[2].weight.copy_(body.net[2].weight[torch.randperm(96,generator=gen(98341+seed))])
 if mode=='bodyOnly':ctr=Factors().eval()
 if mode=='compilerOnly':s=torch.zeros_like(s)
 if mode=='wrongProgram':tp=tp.roll(1,0)
 if mode=='joint':ctr=m['joint']
 if alt:ctr=alt
 truth=torch.from_numpy(ref).long()
 firstfail=torch.full((n,),-1)
 reason=torch.zeros((n,),dtype=torch.long)
 if mode!='compilerOnly':
  firstfail[s!=tk(initial)]=0;reason[firstfail==0]=1
 # compiler-only gets the best chance to match outputs even though the initial state is absent
 idx=torch.arange(n)[firstfail<0];s=s[idx];p=torch.zeros_like(s);c=torch.zeros_like(s)
 for j in range(len(ref)):
  if not len(idx):break
  x=tp[idx,p]
  src=body.code(s,torch.ones_like(s)) if mode=='post' else s
  raw=ctr(src,x,p,c)
  _,a,p1,c1,h=split(raw[:,:23],[3,5,8,5,2])
  if mode in ('post','bypass'):
   w1,w2=split(raw[:,23:],[24,4]);s1=w1*4+w2
  else:s1=body.code(s,a)
  actual=torch.stack([s1,a,p1,c1,h],1)
  diff=(actual!=truth[j,idx])
  err=diff.any(1)
  firstfail[idx[err]]=j+1;reason[idx[err]]=2+diff[err].long().argmax(1)
  keep=(~err)&(h==0)
  idx=idx[keep];s=s1[keep];p=p1[keep];c=c1[keep]
 assert not len(idx)
 return torch.stack([firstfail,reason],1).numpy()
def experiment():
 rows=[];traces={};test=task()
 for s in S:
  m=load_machine(s);torch.manual_seed(61981+s)
  for mode in ['fact','joint','soft','softNoGuard','flat','bypass','post','compilerOnly','randomCore','scramble','wrongProgram','bodyOnly']:
   alt=None
   if mode in ['soft','softNoGuard','flat','bypass','post']:
    alt=config(mode);alt.load_state_dict(torch.load(f'models/e1_{mode}_{s}.pt',map_location='cpu',weights_only=True));alt.eval()
   out=evaluate(m,mode,test,s,alt)
   params=0 if mode=='compilerOnly' else npar(m['eye'])+(npar(alt) if alt else npar(m['joint' if mode=='joint' else 'fact']))+(0 if mode=='bypass' else npar(m['body']))
   # compilerOnly actually executes a trained model on a constant state as a favourable proxy
   if mode=='compilerOnly':params=npar(m['body'])+npar(m['fact'])
   rows.append(dict(seed=s,mode=mode,n=len(out),parameters=params,full=(out[:,0]<0).mean(),sense=(out[:,1]==1).mean(),stateFirst=(out[:,1]==2).mean(),actionFirst=(out[:,1]==3).mean(),flowFirst=(out[:,1]>=4).mean()))
   traces[f'{s}_{mode}']=out
   print(s,mode,rows[-1]['full'],flush=True)
 dump('summary/E1_seed.csv',rows)
 atomicnp('raw/E1.npz',**traces)
 dump('summary/E1.csv',[dict(mode=k,**{j:np.mean([r[j] for r in rows if r['mode']==k]) for j in list(rows[0])[2:]}) for k in dict.fromkeys(r['mode'] for r in rows)])
if __name__=='__main__':
 for s in S:train_alt(s,'e1')
 experiment()

