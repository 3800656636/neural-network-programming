from pushfeedback import *
class Post(nn.Module):
 # Similar trainable size, same two conv layers and same inputs. Learned correction in output space.
 def __init__(self):
  super().__init__()
  self.a=nn.Linear(168,96)
  self.s=nn.Sequential(nn.Conv2d(96,69,3,padding=1),nn.SiLU(),nn.Conv2d(69,96,3,padding=1)).to(memory_format=torch.channels_last)
  self.last=nn.Sequential(nn.SiLU(),nn.Linear(96,24))
 def forward(self,x):
  h=self.a(x)
  h=h+self.s(h.reshape(-1,8,8,96).permute(0,3,1,2)).flatten(2).transpose(1,2)
  return self.last(h)
@torch.no_grad()
def dry(net,id):
 f=Path(f'raw/H_dry_{id}.npz')
 z,a,y=series(id)
 info={}
 for b in range(0,len(z),64):
  sl=slice(b,b+64)
  w=z[sl,-1].reshape(-1,64,24);m=a[sl,0,:4]
  u=net.act(m)[:,-1]
  responses=[];donors=[]
  for angle in range(4):
   target,p=execute(net,z[sl],a[sl,angle,:4])
   last=p[:,-1]
   if angle==0:original=last
   responses.append(target[:,0].reshape(-1,64,24))
   donors.append(generate(net,w,u,last))
  base=responses[0]
  torch.testing.assert_close(base,donors[0],atol=2e-6,rtol=1e-5)
  val=dict(z=w,u=u,base=base,p=original,y=y[sl,:,0].view(-1,4,64,24))
  val['remapped']=responses[1]
  for label,cand in [('input',responses),('donor',donors)]:
   stacked=torch.stack(cand,1)
   val['e_'+label]=(stacked[:,None]-val['y'][:,:,None]).square().mean((3,4))
  for k,v in val.items():info.setdefault(k,[]).append(v)
 res={k:torch.cat(v)for k,v in info.items()}
 atomicnp(f,**{k:v for k,v in res.items() if k.startswith('e_')})
 return res
def actual(net):
 f=np.load('models/spatial.npz');d={k:T(v)for k,v in f.items()}
 a=dry(net,1);b=dry(net,3)
 perf={};log=[];z3,cmd3,_y3=series(3);del _y3
 def save(key,v):
  assert torch.isfinite(v).all()
  perf[key]=(v[:,None]-b['y']).square().mean((2,3)).detach()
 for k in ['base','z','remapped']:save(k,b[k])
 for n in [16,64,256]:
  for name in ['base','remapped']:
   x=a[name][:n]-a['z'][:n];y=a['y'][:n,1]-a['z'][:n]
   scale=(x*y).sum()/x.square().sum()
   save(f'scalar_{name}_{n}',b['z']+scale*(b[name]-b['z']))
   log.append(dict(budget=n,method='scalar_'+name,params=1,seed=0,scale=scale.item()))
  for trial,seed in enumerate(TRIALS):
   for kind in ['warm','cold','out']:
    isout=kind=='out';tag=f'{kind}_{n}_{seed}';torch.manual_seed(seed)
    m=(Post() if isout else Spatial()).cuda()
    if kind=='warm':m.load_state_dict(loadpt(f'models/spatial_both_response_{seed}.pt'))
    train=feat(a['p'],a['u'],d,'both')
    test=feat(b['p'],b['u'],d,'both')
    def compute(b,x,i):
     change=m(x[i])
     if isout:return b['base'][i]+change*.25
     return generate(net,b['z'][i],b['u'][i],b['p'][i]+change*d['scale'])
    def loss(i):return (compute(a,train,i)-a['y'][i,1]).square().mean()/.1
    def run(m,key):
     with torch.no_grad():
      ys=[]
      for i in range(0,len(test),64):
       ix=slice(i,i+64);out=compute(b,test,ix)
       if not isout and i==0:
        # Equivalence with the real full frozen prediction after replacing the fifth content only.
        z,cmd=z3,cmd3
        change=m(test[ix])*d['scale']
        ref=execute(net,z[ix],cmd[ix,0,:4],patch=lambda j,q:q+change if j==4 else q)[0][:,0]
        torch.testing.assert_close(ref,out.flatten(1),atol=2.e-6,rtol=1e-5)
       ys.append(out)
      save(key,torch.cat(ys))
    if kind=='warm'and n==16:run(m,'archive_'+str(seed))
    path=Path(f'models/physics_{tag}.pt')
    if path.exists():m.load_state_dict(loadpt(path))
    else:
     graphlearn(m,loss,300,32,n,seed+569714,.00035 if kind=='warm'else .0015,clip=1.)
     torch.save(m.state_dict(),path)
    run(m,tag)
    log.append(dict(budget=n,method=kind,params=npar(m),seed=seed,updates=300,fitError=np.mean([float(loss(ix).detach())*.1 for ix in torch.arange(n,device='cuda').split(32)])))
    print('fit',tag,npar(m),log[-1]['fitError'],flush=True)
 dump('summary/H_push_actual_fit.csv',log)
 atomicnp('raw/H_push_actual.npz',**perf)
if __name__=='__main__':
 net=getnet()[-1];init=digest(net)
 actual(net)
 assert digest(net)==init


