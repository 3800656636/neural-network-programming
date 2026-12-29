from pushwrite import *
TRIALS=[8460,8461,8462]
class Spatial(nn.Module):
 def __init__(self):
  super().__init__()
  self.a=nn.Linear(168,96)
  self.s=nn.Sequential(nn.Conv2d(96,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,96,3,padding=1)).to(memory_format=torch.channels_last)
  self.last=nn.Sequential(nn.SiLU(),nn.Linear(96,120))
 def forward(self,x):
  h=self.a(x)
  h=h+self.s(h.reshape(-1,8,8,96).permute(0,3,1,2)).flatten(2).transpose(1,2)
  return self.last(h)
def generate(net,w,u,p):
 return w+net.generator(torch.zeros_like(w),torch.cat([w,u,p],-1))
def feat(p,u,d,kind):
 x=(torch.cat([p,u],-1)-d['mean'])/d['sd']
 if kind=='content':return torch.cat([x[:,:,:120],torch.zeros_like(u)],-1)
 if kind=='act':return torch.cat([torch.zeros_like(p),x[:,:,120:]],-1)
 assert kind=='both'
 return x
@torch.no_grad()
def harvest(net,z,a,goal=None,identity=False):
 out=[];pace=Pacer()
 for b in range(0,len(z),64):
  sl=slice(b,b+64)
  w=z[sl,-1].reshape(-1,64,24)
  m=a[sl];new=m if identity else transform(m)
  u=net.act(m)[:,-1]
  base,p=execute(net,z[sl],m)
  alt,q=execute(net,z[sl],new)
  p=p[:,-1];q=q[:,-1]
  torch.testing.assert_close(base[:,0],generate(net,w,u,p).flatten(1),atol=2e-6,rtol=1.e-5)
  out.append([w,u,p,q,(alt[:,0] if goal is None else goal[sl]).view(-1,64,24)])
  pace.tick((b//64+1)*16)
 return [torch.cat(x)for x in zip(*out)]
def train_fb(net):
 f=np.load(ARCH/'archive_io.npz')
 z=T(f['z']);a=T(f['a'])
 w,u,p,q,target=harvest(net,z,a)
 x=torch.cat([p,u],-1)
 d={'mean':x.mean([0,1]),'sd':x.std([0,1]).clamp_min(.001),'scale':(q-p).std()}
 atomicnp('models/spatial.npz',**d)
 norm=(generate(net,w[:512],u[:512],p[:512])-target[:512]).square().mean()
 stats=[]
 for kind in ['both','content','act']:
  xx=feat(p,u,d,kind)
  for obj in ['response','content']:
   for seed in TRIALS:
    torch.manual_seed(seed)
    m=Spatial().cuda()
    f=Path(f'models/spatial_{kind}_{obj}_{seed}.pt')
    def loss(ix):
     new=p[ix]+m(xx[ix])*d['scale']
     if obj=='content':return (new-q[ix]).square().mean()/d['scale'].square()
     return (generate(net,w[ix],u[ix],new)-target[ix]).square().mean()/norm
    if not f.exists():
     graphlearn(m,loss,1800,40,len(z),seed+12501,.0015,clip=1.)
     torch.save(m.state_dict(),f)
    else:m.load_state_dict(loadpt(f))
    with torch.no_grad():
     e=loss(torch.arange(128,device='cuda')).item()
     assert np.isfinite(e)
     print(kind,obj,seed,npar(m),e,flush=True)
     stats.append(dict(kind=kind,obj=obj,seed=seed,params=npar(m),steps=1800,batch=40,trainFirst128=e))
 dump('summary/H_push_fb_train.csv',stats)
@torch.no_grad()
def test_fb(net):
 d={k:T(v)for k,v in np.load('models/spatial.npz').items()}
 z,a,y=series(2)
 pc=Pacer()
 perf={}
 for kind in ['both','content','act']:
  for obj in ['response','content']:
   for seed in TRIALS:
    m=Spatial().cuda()
    m.load_state_dict(loadpt(f'models/spatial_{kind}_{obj}_{seed}.pt'))
    for b in range(0,len(z),64):
     sl=slice(b,b+64);xz=z[sl];cmd=a[sl,0];u=net.act(cmd)[:,3:];v=net.act(a[sl,1])[:,3:]
     for r in [1,2]:
      def patch(j,q):
       if j%5!=4:return q
       q=q+m(feat(q,u[:,j//5],d,kind))*d['scale']
       if r==2:q=q+m(feat(q,v[:,j//5],d,kind))*d['scale']
       return q
      out=execute(net,xz,cmd,2,patch)[0]
      e=(out-y[sl,r]).square().mean(-1)
      perf.setdefault(f'r{r}_{kind}_{obj}_{seed}',[]).append(ar(e))
     pc.tick((b//64+1)*16)
    print('test',kind,obj,seed,flush=True)
 atomicnp('raw/H_push_response_2.npz',**{k:np.concatenate(v)for k,v in perf.items()})
if __name__=='__main__':
 net=getnet()[-1];init=digest(net)
 if 'fit'in sys.argv:train_fb(net)
 if 'test'in sys.argv:
  if not Path('raw/H_push_write_2.npz').exists():evaluate(net,2)
  test_fb(net)
 assert digest(net)==init

