from base36 import *
# Synthetic four-body experiment. No analytic transform/code correspondence is available to the models.
SIZE=[100000,500000,1000000,5000000,10000000,50000000,100000000]
SEEDS=[3601,3602,3603]
OPS=12
def basis():
 return torch.linalg.qr(to(np.random.default_rng(36011).standard_normal((8,8)),torch.float64))[0].float()
def draw(n,seed,ood=False):
 g=G(seed);a=torch.rand(n,4,1,generator=g,device=dev)*(2*math.pi)
 speed=torch.rand(n,4,1,generator=g,device=dev)*(.30 if ood else .60)+(1.02 if ood else .4)
 return torch.cat([a.cos(),a.sin()],-1)*speed
def rule(v,op,knob=None):
 # state in physical coordinates. v [n,4,2].
 r=torch.arange(4,device=dev);who=op//3;typ=op%3
 cross=torch.roll(v[:,:,0],-1,1)
 if knob is None:knob=torch.zeros(len(v),2,device=dev)
 a=torch.where(typ[:,None]==2,.65+cross*.85,torch.where(typ[:,None]==0,math.pi/2,-math.pi/2))
 a=a+.75*knob[:,0:1]+knob[:,1:2]*torch.roll(v[:,:,1],1,1)*.55
 c,s=a.cos(),a.sin()
 x,y=v.unbind(-1)
 return torch.where((who[:,None]==r)[:,:,None],torch.stack([x*c-y*s,y*c+x*s],2),v)
def sensor(v):return v.flatten(1)@Q
def truth(n,seed,L,ood=False,param=False):
 v=draw(n,seed,ood)
 op=torch.randint(OPS,(L,n),generator=G(seed+1),device=dev)
 args=torch.rand(L,n,2,generator=G(seed+2),device=dev)*2-1 if param else [None]*L
 hist=[v]
 for a,k in zip(op,args):hist.append(rule(hist[-1],a,k))
 return sensor(v),op,args,torch.stack(hist[1:])
def training(seed,n=131072,param=False):
 x,op,k,out=truth(n,seed,1,param=param)
 return x,op[0],k[0],sensor(out[0])
Q=basis();EYE=torch.eye(OPS,device=dev)
class Tower(nn.Module):
 def __init__(self,i,w,o,mixed=False):
  super().__init__();self.input=nn.Linear(i,w);self.mid=nn.ModuleList([nn.Linear(w,w) for j in range(4)])
  self.last=nn.Linear(w,o);self.mixed=mixed
 def forward(self,x):
  x=self.input(x)
  with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.mixed,cache_enabled=False):
   for proj in self.mid:x=x+.65*proj(F.silu(x))
  return self.last(x.float())
def width(size,i,o):
 return max(8,round((-(i+o+5)+math.sqrt((i+o+5)**2+16*(size-o)))/64)*8)
class ScaleNet(nn.Module):
 def __init__(self,target,mode,mixed=False,compiler=0,parametric=False):
  super().__init__()
  self.mode=mode; self.parametric=parametric
  self.cc=compiler
  add=2 if parametric else 0
  if compiler:
   self.ctower=Tower(OPS+add,width(compiler,OPS+add,32),32,mixed)
   i=8+32+8*OPS
  else:i=8+OPS+add+(0 if mode=='plain' else 8*OPS)
  o=8
  if mode in ('bank','basis'):
   o=2;self.bank=nn.Parameter(torch.randn(OPS,2,8)*.35)
  self.w=width(target-(npar(self.ctower) if compiler else 0)- (192 if o==2 else 0),i,o)
  self.core=Tower(i,self.w,o,mixed)
 def forward(self,x,op,arg=None):
  q=EYE[op]
  rulein=torch.cat([q,arg],1) if self.parametric else q
  inputs=[x,self.ctower(rulein) if self.cc else rulein]
  if self.mode!='plain':inputs.append((q[:,:,None]*x[:,None]).flatten(1))
  raw=self.core(torch.cat(inputs,1))
  if self.mode in ('bank','basis'):raw=(raw[:,None]@self.bank[op])[:,0]
  return x+raw
@torch.no_grad()
def evalnet(net,panel):
 x,op,args,tgt=panel
 ys=[]
 chunksize=max(256,min(4096,2**22//net.w))
 for a,k in zip(op,args):
  y=[]
  for j in range(0,len(x),chunksize):
   sl=slice(j,j+chunksize)
   y.append(net(x[sl],a[sl],k[sl] if k is not None else None))
  x=torch.cat(y);ys.append((x@Q.T).view(-1,4,2))
 pred=torch.stack(ys)
 errs=(pred-tgt).norm(dim=-1)
 passive=(op//3)[:,:,None]!=torch.arange(4,device=dev)
 return errs.amax(2),torch.where(passive,errs,0).amax(2)
def rates(err,lengths=[1,4,8,16,32]):
 return np.round(100*cpu((err.cummax(0).values<=.1).float().mean(1))[np.array(lengths)-1],2)
def fit(size,mode,s,tag,steps=1536,n=131072,bs=512,compiler=0,parametric=False,mixed=None,saveweights=False,lrscale=1,train_offset=0):
 dest=Path('raw')/tag;dest.mkdir(exist_ok=True)
 sig=f'{mode}_{size}_{s}_{compiler}'
 if (dest/(sig+'.json')).exists():return
 torch.manual_seed(s+150000)
 if mixed is None:mixed=False
 net=ScaleNet(size,mode,mixed,compiler,parametric).cuda()
 lr=.0028*min(1,(160/max(net.w,180))**.85)*lrscale
 x,a,k,t=training(130200+s+train_offset,n,param=parametric)
 if mode=='basis':
  # Use only the common training pairs to estimate the per-operation write plane.
  with torch.no_grad():
   for i in range(OPS):
    sample=(t-x)[a==i][:512]
    net.bank[i].copy_(torch.linalg.svd(sample.double(),full_matrices=False)[2][:2].float())
  net.bank.requires_grad_(False)
 val=training(3417100,4096,param=parametric)
 def loss(ix):return (net(x[ix],a[ix],k[ix] if parametric else None)-t[ix]).square().mean()
 log=[]
 @torch.no_grad()
 def record(j,ls):
  ev=net(*val[:3]);e=((ev-val[3])@Q.T).reshape(-1,4,2).norm(dim=2)
  log.append([j,float(ls),float(e.square().mean().sqrt()),float((e.amax(1)<=.10).float().mean())])
  if not np.isfinite(log[-1][1:]).all():raise ValueError('divergence')
 torch.cuda.reset_peak_memory_stats()
 t0=time.time()
 last=graphlearn(net,loss,steps,bs,n,24990+s,lr,.001,record,[steps//8,steps//4,steps//2,steps*3//4,steps])
 secs=time.time()-t0
 for module in net.modules():
  if isinstance(module,Tower):module.mixed=False
 N=4096;lab=5013010 if tag.startswith('pilot') else (6205130 if tag.startswith('sensitivity') else 6138100)
 nt=32
 mem=torch.cuda.max_memory_allocated()//1048576
 results={}
 for name,held in [('in',False),('out',True)]:
  panel=truth(N,lab+held*100,nt,held,parametric)
  torch.cuda.synchronize();tm=time.time()
  err,passive=evalnet(net,panel)
  torch.cuda.synchronize();ts=time.time()-tm
  results[name]=err;results['side'+name]=passive
  if not held:dur=ts
 if saveweights:torch.save(net.state_dict(),dest/(sig+'.pt'))
 meta=dict(mode=mode,target=size,seed=s,params=npar(net),width=net.w,compiler=compiler,compiler_params=npar(net.ctower) if compiler else 0,stepcount=steps,batch=bs,n=n,lr=lr,mixed=mixed,train_sec=secs,eval_sec=dur,testN=N,evalL=nt,peakMB=mem,val=log,train_offset=train_offset)
 atomicnp(dest/(sig+'.npz'),**results)
 jdump(dest/(sig+'.json'),meta)
 print(tag,s,mode,size,compiler,npar(net),net.w,round(secs,2),mem,np.round(np.array(log)[:,2],5),'ID',rates(results['in']),'OOD',rates(results['out']),flush=True)
def sweep(tag):
 print(gpuinfo(),flush=True)
 if tag=='pilot2G':
  for size in [100000,1000000,10000000,100000000]:
   for mode in (['plain','gated','basis'] if size<1e8 else ['gated','basis']):
    fit(size,mode,3581,tag,steps=768 if size<=1000000 else 512)
    gc.collect();torch.cuda.empty_cache()
 elif tag=='primaryG':
  for size in SIZE:
   for s in SEEDS:
    for mode in ['plain','gated','basis']:
     fit(size,mode,s,tag,saveweights=(s==SEEDS[0] or size<=1e6))
     gc.collect();torch.cuda.empty_cache()
 elif tag=='allocG':
  for s in SEEDS:
   for c in [0,100000,500000,1000000,2000000,5000000]:
    fit(10000000,'basis',s,tag,compiler=c,parametric=True)
    gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':sweep(sys.argv[1])




