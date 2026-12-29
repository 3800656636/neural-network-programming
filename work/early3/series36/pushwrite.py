from pushmodel import *
seedseq=[3661,3662,3663]
class Mapper(nn.Module):
 def __init__(self,inp):
  super().__init__()
  self.model=nn.Sequential(nn.Linear(inp,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,120))
 def forward(self,x):return self.model(x)
@torch.no_grad()
def collect(net):
 d=np.load(ARCH/'archive_io.npz')
 z=T(d['z']);a=T(d['a'])
 # Source and target activations are recorded from the same frozen model. Their future sensor targets are not loaded.
 bank=[];acts=[];correct=[];pace=Pacer()
 for i in range(0,len(z),96):
  zz=z[i:i+96];aa=a[i:i+96];bb=transform(aa)
  _,p=execute(net,zz,aa)
  _,q=execute(net,zz,bb)
  bank.append(p[:,-1]);correct.append(q[:,-1]);acts.append(net.act(aa)[:,-1])
  pace.tick((i//96+1)*16)
 return [torch.cat(v).flatten(0,1)for v in (bank,correct,acts)]
def train(net):
 X,Y,U=collect(net);delta=Y-X;Tstd=delta.std().clamp_min(1e-8)
 scalars={}
 for kind in ['content','withAction']:
  x=X if kind=='content' else torch.cat([X,U],1)
  mu=x.mean(0);sig=x.std(0).clamp_min(.001)
  x=(x-mu)/sig;y=delta/Tstd
  # Ridge fit via accumulated double-precision normal equations.
  cov=0.;cross=0.;ys=y.mean(0)
  for a,b in zip(x.split(8192),y.split(8192)):
   cov=cov+a.double().T@a.double()
   cross=cross+a.double().T@(b-ys).double()
  w=torch.linalg.solve(cov+len(x)*.0002*torch.eye(x.shape[1],device='cuda'),cross).float()
  atomicnp(f'models/push_{kind}.npz',mu=mu,sd=sig,scale=Tstd,W=w,b=ys,mean=delta.mean(0))
  for s in seedseq:
   f=Path(f'models/push_{kind}_{s}.pt')
   torch.manual_seed(s)
   m=Mapper(x.shape[1]).cuda()
   if f.exists():m.load_state_dict(loadpt(f))
   else:
    def loss(ii):return F.mse_loss(m(x[ii]),y[ii])
    value=graphlearn(m,loss,3200,1024,len(x),s+1801,lr=.002,clip=2)
    torch.save(m.state_dict(),f)
   with torch.no_grad():
    err=np.mean([F.mse_loss(m(a),b).item()for a,b in zip(x.split(8192),y.split(8192))])
    scalars[f'{kind}_{s}']=dict(parameters=npar(m),trainErr=err,rows=len(x))
   print('map',kind,s,npar(m),err,flush=True)
 jdump('summary/H_push_maps.json',scalars)
class Apply:
 def __init__(self,kind):
  self.kind=kind
  self.stats={k:T(v)for k,v in np.load(f'models/push_{kind}.npz').items()}
  self.maps=[]
  for s in seedseq:
   m=Mapper(len(self.stats['mu'])).cuda()
   m.load_state_dict(loadpt(f'models/push_{kind}_{s}.pt'));self.maps.append(m.eval().requires_grad_(False))
 def apply(self,p,u,algorithm):
  d=self.stats;x=p if self.kind=='content' else torch.cat([p,u],-1)
  z=(x-d['mu'])/d['sd']
  if algorithm=='linear':delta=z@d['W']+d['b']
  else:delta=self.maps[algorithm](z)
  return p+delta*d['scale']
@torch.no_grad()
def evaluate(net,held=0):
 learner=Apply('content');joint=Apply('withAction')
 z,a,y=series(held)
 obs=[];perf={};pc=Pacer()
 mu=T(np.load(ARCH/'centers.npz')['neutral'])
 for start in range(0,len(z),64):
  sl=slice(start,start+64);state=z[sl];cmd=a[sl,0];original,p=execute(net,state,cmd,2)
  for rot in [1,2]:
   dest=a[sl,rot]
   truth=y[sl,rot]
   ref,donor=execute(net,state,dest,2)
   origerr=(original-truth).square().mean(-1)
   def score(method,out):
    e=(out-truth).square().mean(-1)
    move=(out-original);want=(ref-original)
    delta=move.square().mean(-1);gap=(out-ref).square().mean(-1)
    projection=(move*want).mean(-1)
    key=f'r{rot}_{method}'
    perf.setdefault(key,[]).append(ar(torch.stack([e,delta,gap,projection],-1)))
   score('native',original);score('remapInput',ref)
   score('static',state[:,-1:].expand_as(original))
   def run(method,rewrite,b=cmd,verify=None):
    pred,_=execute(net,state,b,2,patch=rewrite)
    if verify is not None:torch.testing.assert_close(pred,verify,atol=1e-6,rtol=1e-6)
    score(method,pred)
   run('writeNative',lambda j,q:p[:,j],verify=original)
   run('contentDonor',lambda j,q:donor[:,j])
   run('actionOnly',lambda j,q:p[:,j],b=dest)
   run('jointDonor',lambda j,q:donor[:,j],b=dest,verify=ref)
   run('lastOnly',lambda j,q:donor[:,j] if j%5==4 else q)
   run('firstOnly',lambda j,q:donor[:,j] if j%5==0 else q)
   run('earlyOnly',lambda j,q:donor[:,j] if j%5<4 else q)
   run('rolledDonor',lambda j,q:donor[:,j].roll(1,0))
   run('neutral',lambda j,q:mu[j%5][None].expand_as(q))
   wrong=execute(net,state,a[sl,3],2)[1]
   run('wrong',lambda j,q:wrong[:,j])
   u=net.act(cmd)[:,3:]
   halfway=net.act(a[sl,1])[:,3:]
   for machine in (learner,joint):
    for method in ['linear',0,1,2]:
     def apply(j,q):
      if j%5!=4:return q
      v=machine.apply(q,u[:,j//5],method)
      if rot==2:v=machine.apply(v,halfway[:,j//5],method)
      return v
     run(machine.kind+'_'+str(method),apply)
   score('undo',net(state,cmd,2))
   assert torch.equal(original,net(state,cmd,2))
  print('test',start,len(state),flush=True)
  pc.tick((start//64+1)*16)
 atomicnp(f'raw/H_push_write_{held}.npz',**{k:np.concatenate(v)for k,v in perf.items()})
if __name__=='__main__':
 target=getnet()[-1];hash0=digest(target)
 if 'train'in sys.argv:train(target)
 if 'test'in sys.argv:evaluate(target)
 assert digest(target)==hash0

