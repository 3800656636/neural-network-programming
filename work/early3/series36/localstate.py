# CPU task evaluation on generated hidden states; no dynamic GPU allocation.
from base36 import *
S=[3111,3112,3113]
def T(x,dtype=None):return torch.as_tensor(x,dtype=dtype)
def cg(s):return torch.Generator().manual_seed(int(s))
class Frozen:
 def __init__(self,s):
  with np.load(f'data/interface{s}.npz') as f:
   for k,v in f.items():setattr(self,k,T(v))
  self.old=self.left@self.right
  self.B=torch.cat([self.W,self.C],1)
 def read(self,h):return h@self.W+self.bias
 def vel(self,h):return F.silu(h@self.L.T+self.l)@self.R.T+self.r
 def load(self,h):return (h@self.C-self.center)*10
 def jac(self,h):
  v=h@self.L.T+self.l;a=v.sigmoid()
  return (self.R*(a*(1+v*(1-a)))[:,None,:])@self.L
 def write(self,h,z=None,cache=None,protect=False):
  x=h
  if z is not None:x=x+(z-self.read(h))@self.D
  if cache is not None:x=x+((cache-self.load(h))*.10)@self.C.T
  if protect:
   y=self.vel(h)
   for _ in range(2):
    J=self.jac(x)@self.P
    x=x+torch.linalg.solve(J@J.transpose(1,2)+1.e-7*torch.eye(4),(y-self.vel(x))[:,:,None]).transpose(1,2).bmm(J)[:,0]
  return x
 def turn(self,x,cmd,old=False):
  M=self.old if old else self.M
  out=x.clone()
  for k in [1,2,5,6]:
   rows=cmd==k
   inp=x[rows];out[rows]=inp+inp@M[k]
  return out
def rot(v,a):
 v=v.reshape(-1,2,2);ball=(a-1)//4
 z=torch.stack([-v[:,:,1],v[:,:,0]],2)*torch.where((a%2).bool(),1.,-1.)[:,None,None]
 return torch.where((torch.arange(2)==ball[:,None])[:,:,None],z,v).flatten(1)
def velerr(y,v):return (y-v).view(-1,2,2).norm(dim=2).amax(1)
def testset(tag,s):
 with np.load('data/'+tag+'.npz')as f:return [T(f[k])for k in [str(s),'p','v']]
def commands(n,seed,k):
 return T([1,2,5,6])[torch.randint(4,(k,n),generator=cg(seed))]
def sample_order(n,seed):return torch.rand(n,4,generator=cg(seed)).argsort(1)
def evaluate(m,before,x,z,wanted,v,mask,order,turns=None,old=False,returnTrace=False):
 # No label enters the executable state. Simulator's wanted conditions and trajectory only score.
 n=len(x);base=m.vel(before);delta=velerr(m.vel(x),base)
 tx=m.read(x);sign=tx>0
 edit=(wanted==sign)|~mask
 other=((((z>0)!=sign)&~mask).any(1))
 backup=(m.load(x)-m.load(before)).abs().amax(1)
 maxerr=velerr(m.vel(x),v);maxv=maxerr.clone()
 if turns is not None:
  for a in turns:
   x=m.turn(x,a,old);v=rot(v,a);maxerr=torch.maximum(maxerr,velerr(m.vel(x),v))
 allright=torch.ones(n,dtype=torch.bool)
 for ix in order.T:
  bit=m.read(x).gather(1,ix[:,None])[:,0]>0
  ref=wanted.gather(1,ix[:,None])[:,0]
  allright&=bit==ref
  x=m.turn(x,(1-ix//2)*4+2-bit.long(),old)
  v=rot(v,(1-ix//2)*4+2-ref.long())
  maxerr=torch.maximum(maxerr,velerr(m.vel(x),v))
 er=torch.stack([maxerr,maxv,delta,backup,(tx-z).abs().masked_fill(mask,0.).amax(1),edit.all(1).float(),other.float(),allright.float(),(m.load(x)-m.load(before)).abs().amax(1)],1)
 return er
def report(er):
 ok=(er[:,0]<=.10)&er[:,7].bool()
 return dict(p=float(ok.float().mean()),strict=float(((er[:,0]<=.05)&er[:,7].bool()).float().mean()),complete=float((ok&(er[:,8]<=.01)&(er[:,4]<=.01)).float().mean()),target=float(er[:,5].mean()),side=float(er[:,6].mean()),cache=float((er[:,8]>.01).float().mean()),velDamage=float((er[:,1]>.1).float().mean()),velP95=float(er[:,2].quantile(.95)),choice=float(er[:,7].mean()))
def grouped(rows,keys,nums):
 dd={}
 for r in rows:dd.setdefault(tuple(r[k] for k in keys),[]).append(r)
 return [{**dict(zip(keys,k)),**{j:np.mean([r[j] for r in a]) for j in nums},'runs':len(a)} for k,a in dd.items()]

