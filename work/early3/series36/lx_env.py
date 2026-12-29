from lx_native import *
from lx_probe import indexes
from base36 import graphlearn
from torch import nn
import torch.nn.functional as F
root2=o
torch.cuda.set_per_process_memory_fraction(.50)
def response(net,w,u,p):
 return w+net.generator(torch.zeros_like(w),torch.cat([w,u,p],-1))
def leaves(k,s=1):
 f=parts(k)
 z=T(f['z'][s]);a=T(f['a']);y=T(f['y'][s])
 return z,a,y
def native(net,k):
 z,a,y=leaves(k);z=z.repeat_interleave(16,0)
 w=z[:,-1].view(-1,64,24);u=net.act(a)[:,-1]
 p,v=run(net,z,a)
 torch.testing.assert_close(p,response(net,w,u,v[:,4]).flatten(1),atol=2e-6,rtol=1e-5)
 return z,a,w,u,v,y
class Field(nn.Module):
 def __init__(self):
  super().__init__()
  self.blocks=nn.Sequential(nn.Linear(120*3+4,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,120))
  self.bias=nn.Parameter(torch.zeros(1,64,120))
 def forward(self,x):return self.blocks(x)
def inputs(v,mean,g):
 h=v[:,4]-mean
 diff=h-h.reshape(-1,16,64,120).mean(1,keepdim=True).expand(-1,16,-1,-1).reshape_as(h)
 return torch.cat([h,diff,v[:,4]-v[:,0],g],-1)
def words():
 b=np.load(o/'bridge1.npz');p=b['post'][-4:].T
 return T(np.r_[np.log(p/p.mean(0)).clip(-4,4),np.zeros((1,4))])
def feat(k,lookup):
 return lookup[L(indexes(1,k)[:,4])]
def training(net):
 seed=220407;torch.manual_seed(seed);m=Field().cuda()
 lookup=words()
 mu=T(np.load(o/'intervention1.npz')['neutral'])[4]
 t=time.time();rs=[]
 for k in range(256,512,8):
  _,_,w,u,v,y=native(net,k)
  x=inputs(v,mu,feat(k,lookup)).half()
  rs.append((w,u,v[:,4],x,y[:,:16].reshape(-1,64,24)))
 w,u,p,x,y=[torch.cat(a).reshape(256,16,64,-1)for a in zip(*rs)];del rs
 target=(y-w).mean((0,1))
 print('prepared',time.time()-t,flush=True)
 def loss(i):
  def take(v):return v[i].flatten(0,1)
  return (response(net,take(w),take(u),take(p)+m.bias)-take(y)).square().mean()
 def cb(n,err):print(n,float(err),flush=True)
 graphlearn(m,loss,620,4,256,seed,.48,0.,cb=cb,checkpoints=(50,200,620),params=[m.bias])
 m.bias.requires_grad_(False)
 torch.save(dict(model=m.state_dict(),mean=mu,target=target,lookup=lookup),o/'control_init.pt')
 def contrast(i):
  def take(v):return v[i].flatten(0,1)
  dx=m(take(x).float());q=take(p)+m.bias+dx
  pred=response(net,take(w),take(u),q).view(len(i),16,-1)
  actual=y[i].flatten(2)
  err=pred-actual
  mm=err.mean(1,keepdim=True)
  # Match relative action effects to observed future features. Learn to keep the common error independent of action.
  rel=(err-mm).square().mean()
  costs=(pred.square().mean(-1)[:,None]-2*(actual@pred.transpose(1,2))/1536)
  diff=(costs-costs.mean(-1,keepdim=True))
  rank=F.cross_entropy((-diff/.015).flatten(0,1),torch.arange(16,device='cuda').repeat(len(i)))
  return rel+.01*mm.square().mean()+.0001*dx.square().mean()+.02*rank
 graphlearn(m,contrast,1450,4,256,seed+1,.002,.001,cb=cb,checkpoints=(200,750,1450))
 torch.save(dict(model=m.state_dict(),mean=mu,target=target,lookup=lookup),o/'control.pt')
 print('trained',time.time()-t,flush=True)
def balance(net,w,u,p,shift):
 x=p.detach()
 for _ in range(3):
  x.requires_grad_(True)
  pred=response(net,w,u,x)
  e=(pred-w-shift).square().sum((1,2))
  grad=torch.autograd.grad(e.sum(),x)[0]
  gap=(e.view(-1,16)-e.view(-1,16).mean(1,keepdim=True)).flatten()
  step=gap/grad.square().sum((1,2)).clamp_min(.00001)
  x=(x-step[:,None,None]*grad).detach()
 return x
def test(net):
 d=torch.load(o/'control.pt',map_location='cuda',weights_only=True)
 m=Field().cuda();m.load_state_dict(d['model']);m.requires_grad_(False).eval()
 rows=[]
 for k in range(512,896,8):
  z,a,w,u,v,y=native(net,k);h=v[:,4]
  g=feat(k,d['lookup']);x=inputs(v,d['mean'],g)
  dx=m(x)
  rp=h+m.bias
  q=rp+dx
  variants=dict(base=h,static=rp,contrast=h+dx,both=q,
    balance_static=balance(net,w,u,rp,d['target']),balance_both=balance(net,w,u,q,d['target']),
    wrong_slot=rp+dx.roll(31,1),shuffle=rp+dx.reshape(8,16,64,120).roll(7,1).flatten(0,1),
    no_lex=rp+m(inputs(v,d['mean'],torch.zeros_like(g))))
  pred=[]
  for name,signal in variants.items():
   # Execute the unchanged state machine by writing to the fifth native proposal only.
   delta=torch.zeros_like(v);delta[:,4]=signal-h
   outp,replayed=run(net,z,a,delta)
   torch.testing.assert_close(outp,response(net,w,u,replayed[:,4]).flatten(1),atol=5e-5,rtol=1e-5)
   pred.append(outp.view(8,16,-1))
  pp=torch.stack(pred,1)
  cost=(pp-y[:,None,-1:]).square().mean(-1)
  if k<640:
   rows.append(ar((pp-y[:,None,:16]).square().mean((2,3))))
  np.savez_compressed(o/'trace'/f'field{k}.npz',cost=ar(cost),keys=list(variants))
  if k%80==0:print('execute',k,flush=True)
 err=np.concatenate(rows).mean(0)
 print('cal',dict(zip(variants,err)),flush=True)
 np.savez(o/'pick.npz',keys=list(variants),loss=err,choice=err[:6].argmin())
if __name__=='__main__':
 net=load()[-1];orig=digest(net)
 if not (o/'control.pt').exists():training(net)
 test(net);assert digest(net)==orig


