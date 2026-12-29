from sym import *
def sample(n,seed):
 g=rng(seed)
 def u(*sh):return torch.rand(*sh,device=dev,generator=g)
 p=1.6*u(n,4)-.8
 a=u(n,2,1)*6.283185307
 v=(torch.cat([a.cos(),a.sin()],2)*(.4+.6*u(n,2,1))).flatten(1)
 return p,v
def jac(b,h):
 l,r=b.read[0],b.read[2]
 a=l(h);t=a.sigmoid()
 return (r.weight*(t*(1+a*(1-t)))[:,None])@l.weight
class Interface:
 def __init__(self,s):
  b,m=load(s); self.b=b;self.m=m
  ws=torch.load(f'nets/guards_{s}.pt',weights_only=True,map_location=dev)
  W,bias=ws['internal'];D=ws['D']
  self.M=sym(m,(W,bias),D)
  # Calibration uses unlabeled frozen states. No fit to position, program, or future outcome.
  h=b(images(*sample(4096,323000+s)))
  scale=(h@W+bias).std(0)*3**.5
  self.W=W/scale; self.bias=bias/scale;self.D=D*scale[:,None]
  # Search the joint null space of condition read/write and four motion subspaces.
  Z=self.M[[1,2,5,6]].double()
  block=torch.cat([self.W.double(),self.D.T.double(),Z.flatten(0,1).T,Z.transpose(1,2).flatten(0,1).T],1)
  U,S,_=torch.linalg.svd(block,full_matrices=False)
  self.dim=int((S>1.e-5).sum())
  N=U[:,self.dim:]
  # Least first-order sensitivity of the original speed head, averaged over calibration states.
  J=jac(b,h).flatten(0,1).double()@N
  _,_,VT=torch.linalg.svd(J,full_matrices=False)
  self.C=(N@VT[-4:].T).float().contiguous()
  self.center=(h@self.C).mean(0)
  self.amp=.10
  B=torch.cat([self.W,self.C],1).double()
  self.P=(torch.eye(48,device=dev)-B@torch.linalg.pinv(B)).float()
  self.D=torch.linalg.solve(self.D@self.W,self.D)
  print(s,'removed rank',self.dim,'motion and memory coupling',float((Z@self.C.double()).abs().max()),float((self.D@self.C).abs().max()),flush=True)
 def read(self,h):return h@self.W+self.bias
 def load(self,h):return (h@self.C-self.center)/self.amp
 def write(self,h,z=None,cache=None,protect=False):
  x=h
  if z is not None:x=x+(z-self.read(h))@self.D
  if cache is not None:x=x+((cache-self.load(h))*self.amp)@self.C.T
  if protect:
   # Two local readout-preserving corrections, only at explicit writes. No access to reference motion.
   y=self.b.read(h)
   for _ in range(2):
    J=jac(self.b,x)@self.P
    A=J@J.transpose(1,2)+1.e-7*torch.eye(4,device=dev)
    x=x+((y-self.b.read(x))[:,None]@torch.linalg.inv(A)@J)[:,0]
  return x
 def turn(self,x,a,old=False):
  return self.m(x,a) if old else x+(x[:,None]@self.M[a])[:,0]

