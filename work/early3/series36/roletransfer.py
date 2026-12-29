from roles import *
from scipy.optimize import linear_sum_assignment
def block_alt(i,h,o,arch):
 if arch=='relu':return nn.Sequential(nn.Linear(i,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,o))
 if arch=='shallow':return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,o))
 return block(i,h,o)
spec={'small':(3,32,'silu'),'medium':(3,64,'silu'),'wide':(6,128,'silu'),'relu':(6,64,'relu'),'shallow':(12,128,'shallow')}
extra=[4601,4602,4603,4604]
class Latent(nn.Module):
 def __init__(self,name):
  super().__init__();d,h,a=spec[name]
  self.guard=block_alt(33,h,d,a);self.choose=block_alt(10+d,h,5,a);self.flow=block_alt(20+d,h,15,a)
  self.code=None
 def forward(self,s,t,p,c):
  v=self.guard(cat(obsfeat(s),one(t[:,0],5)));q=v.softmax(1)
  if self.code is not None:q=self.code[torch.cdist(q,self.code).argmin(1)]
  a=self.choose(cat(q,one(t[:,1],5),one(t[:,2],5)))
  f=self.flow(cat(q,one(t[:,3],2),one(t[:,4]-1,5),one(p,8),one(c,5)))
  return cat(v[:,:3],a,f)
def getnet(name,s):
 model=Latent(name)
 path=Path(f'models/roles/{name}_{s}.pt')
 if not path.exists():
  path.parent.mkdir(parents=True,exist_ok=True)
  torch.manual_seed(s+41000);model=Latent(name)
  n=65536
  st,t,pc,c,q,a,p2,c2,_=atomic(n,s+5001)
  def loss(i):
   return cel(model(st[i],t[i],pc[i],c[i])[:,3:],[a[i],p2[i],c2[i],(q[i]==2).long()],[5,8,5,2])
  lv=train(model,loss,2000,n,256,s+5100)
  torch.save(model.state_dict(),path);print(name,s,npar(model),lv,flush=True)
 else:model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
 return model.eval().requires_grad_(False)
def signature(net,u):
 # A trace of actions and stop bits at probe instructions. No access to guard labels.
 z=torch.zeros(len(u),dtype=torch.long)
 end=net.flow(cat(u,one(z,2),one(z,5),one(z,8),one(z,5)))[:,-2:].argmax(1)
 actions=[net.choose(cat(u,one(z+a,5),one(z+b,5))).argmax(1)for a,b in [(1,2),(3,4),(4,1),(2,3)]]
 return torch.stack([end]+[torch.where(end==1,0,a) for a in actions],1)
def auto(net,v,s):
 def fidelity(pts,code):
  index=torch.cdist(pts,code).argmin(1)
  return (signature(net,code)[index]==signature(net,pts)).all(1).float().mean().item()
 # Independent of test accuracy. First k attaining perfect agreement or smallest k maximizing calibration fidelity.
 obs=[]
 for k in range(1,13):
  C=centers(v,k,s);f=fidelity(v,C)
  obs.append((k,C,f))
  if f==1:break
 return max(obs,key=lambda p:p[2])
def demos():
 rng=np.random.default_rng(8297689);n=2048
 t=programs(n,74010,rng.integers(2,8,n));i=rng.integers(96,size=n);im=emit(tk(i),447960)
 tr,ts=simulate(i,t);return (t,im,i,tr,ts)
@torch.inference_mode()
def evalmodel(net,s,name,data,m):
 pairs=tk(list(itertools.product(range(96),range(5))))
 tr=(pairs[:,0]//4)%2==0
 v=qc(net,*pairs.T);u=v[tr];held=v[~tr]
 k,c,f=auto(net,u,s)
 results=[];sig=signature(net,held)
 for rule,code in [('raw',None),('k3',centers(u,3,s)),('auto',c)]:
  net.code=code
  zh=held if code is None else code[torch.cdist(held,code).argmin(1)]
  agree=float((sig==signature(net,zh)).all(1).float().mean())
  role=identify(net,zh)
  read=float((role==guard(*pairs[~tr].T)).float().mean())
  pred=evaluate(m,'softNoGuard',data,s,net)
  results.append(dict(seed=s,name=name,params=npar(net),rule=rule,code=0 if code is None else len(code),trainMatch=f if rule=='auto' else '',testMatch=agree,read=read,complete=float((pred[:,0]<0).mean())))
 print(name,s,[(i['rule'],i['code'],round(i['complete'],4)) for i in results],flush=True)
 net.code=None
 return results,dict(train=u,held=held,code=c,signature=signature(net,c),role=guard(*pairs[~tr].T))
def train_panel():
 data=demos()
 rows=[];store={}
 for j,s in enumerate(extra):
  m=load_machine(S[j%len(S)])
  for name in spec:
   model=getnet(name,s)
   a,b=evalmodel(model,s,name,data,m)
   rows+=a
   for k,x in b.items():store[f'{name}_{s}_{k}']=x
   dump('summary/B_auto.csv',rows)
   atomicnp('raw/B_auto.npz',**store)
@torch.inference_mode()
def transfer():
 feats=np.load('raw/B_auto.npz');rows=[]
 panel=[(n,s)for s in extra for n in spec]
 models={(n,s):getnet(n,s)for n,s in panel}
 for i,(n,s) in enumerate(panel):
  src=models[n,s]
  a=lambda k:torch.from_numpy(feats[f'{n}_{s}_{k}'])
  code=a('code')
  donor=a('held')
  sid=torch.cdist(donor,code).argmin(1);which=a('role')
  for m,t in panel:
   if m==n and s==t:continue
   receiver=models[m,t];b=lambda k:torch.from_numpy(feats[f'{m}_{t}_{k}'])
   target=b('code')
   # Align by equality of discrete execution effects under the shared probe protocol. Many-to-one allowed.
   match=(a('signature')[:,None]!=b('signature')[None]).float().mean(2)
   order=match.argmin(1)
   for style in ['effects','shuffle']+(['raw'] if target.shape[1]==code.shape[1] else []):
    translated=target[order[sid]] if style=='effects' else target[order[sid].roll(71)] if style=='shuffle' else donor
    pred=identify(receiver,translated)
    same=(signature(src,donor)==signature(receiver,translated)).all(1)
    group='seed' if n==m else 'scale' if spec[n][2]==spec[m][2] else 'architecture'
    rows.append(dict(donor=n,sourceSeed=s,receiver=m,targetSeed=t,group=group,mode=style,held=len(pred),same=float(same.float().mean()),role=float((pred==which).float().mean())))
 dump('summary/H2_roles.csv',rows)
if __name__=='__main__':train_panel();transfer()
