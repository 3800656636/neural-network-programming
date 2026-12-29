# Synthetic one-ball testbed. This file provides labels, splits and a simulator, not the deployed neural interpreter.
from base36 import *
torch.set_num_threads(2)
L=24; P=8; K=5; NV=4; NS=96; END=4
S=[4101,4102,4103]
def tk(v):return torch.as_tensor(v,dtype=torch.long)
def gen(i):return torch.Generator().manual_seed(i)
def hot(x,n):return torch.eye(n)[x]
def cat(*xs):return torch.cat(xs,-1)
def statefeat(v):return cat(hot(v//4,24),hot(v%4,4))
def tokenfeat(t):return cat(*[hot(t[...,j]-int(j==4),n)for j,n in enumerate([5,5,5,2,5])])
def pcfeat(pc,c):return cat(hot(pc,8),hot(c,5))
def emit(v,seed,noise=.035,ood=False):
 n=v.numel();g=gen(seed)
 def u(*s):return torch.rand(*s,generator=g)
 # Two positions in a padded line sensor. The observed approach line can begin outside the arena.
 p=(v//4).float().view(-1,1,1);speed=(v%2+1)*torch.where(v%4<2,-1,1)
 grid=torch.arange(32).view(1,1,32)-4
 a=p+torch.tensor([-1,0]).view(1,2,1)*speed.view(-1,1,1)
 contrast=((.35+.20*u(n,1,1)) if ood else (.7+.45*u(n,1,1)))
 width=(1.22+.2*u(n,1,1)) if ood else (.69+.4*u(n,1,1))
 return (torch.exp(-.5*((a-grid)/width).square())*contrast+torch.randn(n,2,32,generator=g)*noise).clamp_min(0).flatten(1)
def transit(state,act):
 loc=state//4;vel=state%4
 sign=torch.where(vel<2,-1,1);mag=vel%2+1
 return 4*torch.where(act==1,(loc+sign*mag).clamp(0,23),loc)+torch.where(act==2,(vel+2)%4,torch.where(act==3,vel-vel%2,torch.where(act==4,vel-vel%2+1,vel)))
def guard(st,g):
 wall=((st//4==0)&(st%4<2))|((st//4==23)&(st%4>=2))
 result=(g==0)|((g==1)&wall)|((g==2)&(st%2==1))|((g==3)&(st%2==0))
 return torch.where(g==4,2,result.long())
def step(st,t,pc,c):
 q=guard(st,t[:,0]);stop=(q==2)
 act=torch.where(stop,0,torch.where(q==1,t[:,1],t[:,2]))
 done=(~stop)&((q==1)|(t[:,3]==0));last=done&(c+1==t[:,4])
 pc1=(pc+last.long()).clamp_max(7);c1=torch.where(last|stop,0,c+done.long())
 return q,act,pc1,c1,transit(st,act)
def atomic(n,seed):
 g=gen(seed)
 def r(k):return torch.randint(k,(n,),generator=g)
 st=r(NS);a=r(5);yes=r(5);no=r(5);retry=r(2);count=1+r(5)
 # Hold out all (guard g, true branch action g) except HALT. Restore NOOP for END.
 yes=torch.where(a==yes,(yes+1)%5,yes)
 t=torch.stack([a,yes,no,retry,count],1)
 pc=r(8);c=(torch.rand(n,generator=g)*count).long()
 t[a==4]=tk([4,0,0,0,1]);c[a==4]=0
 q,act,pc1,c1,st1=step(st,t,pc,c)
 return st,t,pc,c,q,act,pc1,c1,st1
def make_ar(n,seed,steps=8):
 st,t,pc,c,*_=atomic(n,seed);seq=[]
 prev=torch.zeros_like(st)
 for i in range(steps):
  q,act,p2,c2,w=step(st,t,pc,c)
  seq.append((st,t.clone(),pc,c,q,act,p2,c2,w,prev))
  t[(p2!=pc)|(c2<c)]=tk([4,0,0,0,1])
  pc,c,st,prev=p2,c2,w,act
 return [torch.stack(vals) for vals in zip(*seq)]
def statements(held=False):
 ls=[]
 for g,hit in itertools.product(range(4),range(5)):
  if (g==hit)!=held:continue
  for k in range(1,6):
   if g==0:ls.append((g,hit,0,0,k))
   else:
    for miss in range(5):ls.append((g,hit,miss,0,k))
    ls.append((g,hit,[0,1,4,3][g],1,k))
 return np.array(ls,dtype=np.int64)
STOP=[4,0,0,0,1]
def tape(rows):
 assert len(rows)<8
 return np.array(list(rows)+[STOP]*(8-len(rows)),dtype=np.int64)
# Precompile a batch, without access to the test scene or the neural model.
def programs(n,seed,length,held=False):
 rng=np.random.default_rng(seed)
 lines=statements(held)
 if np.isscalar(length):length=np.full(n,length)
 t=np.tile(STOP,(n,8,1));which=np.arange(8)[None,:]<np.array(length)[:,None]
 t[which]=lines[rng.integers(len(lines),size=which.sum())]
 return t
def examples():
 # While moving until the wall, then reverse. Slow on a fast crossing, alternate blocks.
 return dict(move=tape([(0,1,0,0,3)]),slow=tape([(2,3,0,0,1)]),until=tape([(1,0,1,1,1)]),
    once=tape([(1,2,1,1,1)]),bounce5=tape([(1,2,1,1,5)]),
    decay=tape([(1,2,1,1,1),(2,3,0,0,1),(1,2,1,1,2)]),
    nested=tape([(0,4,0,0,1),(1,2,1,1,3),(2,3,0,0,1),(0,1,0,0,2),(1,2,1,1,2)]))
def choose_cases(n):
 lengths=np.random.default_rng(6007).integers(2,8,n)
 d={k:programs(n,seed,l,ho) for k,seed,l,ho in [('single',510000,1,False),('multi',511000,lengths,False),('binding',512000,lengths,True),('long',513000,7,False)]}
 d['noise']=d['multi'].copy()
 d['reverse']=np.stack([np.concatenate([t[:j][::-1],t[j:]]) for t,j in zip(d['multi'],lengths)])
 for k,ls in examples().items():d[k]=np.tile(ls,(n,1,1))
 return d
def simulate(st,tape,limit=850):
 # Independent numpy reference dynamics for reporting, never called by the learned machine.
 n=len(st);i=np.arange(n);pc=np.zeros(n,int);c=pc.copy();done=np.zeros(n,bool)
 truth=[];steps=np.zeros(n,int);st=st.copy()
 for j in range(limit):
  q=tape[i,pc];g,yes,no,mode,goal=q.T
  x=st//4;v=st%4;left=v<2;fast=v%2==1
  edge=((x==0)&left)|((x==23)&~left)
  hit=np.choose(g,[np.ones(n,bool),edge,fast,~fast,np.zeros(n,bool)])
  halt=g==4;d=np.where(halt,0,np.where(hit,yes,no))
  x=np.where(d==1,np.clip(x+np.where(left,-1,1)*(1+fast),0,23),x)
  left^=d==2;fast=np.where(d==3,False,np.where(d==4,True,fast))
  st=x*4+(~left)*2+fast
  c+=((mode==0)|hit)&~halt
  advance=c>=goal;pc=np.minimum(pc+advance,7);c[advance]=0
  truth.append(np.stack([st,d,pc,c,halt],1).astype('uint8'))
  steps[(~done)&halt]=j+1;done|=halt
  if done.all():break
 assert done.all(),('reference failed to halt',int((~done).sum()))
 return np.stack(truth),steps
if __name__=='__main__':
 d=choose_cases(4096)
 atomicnp('data/compiled.npz',**d)
 print({k:len(np.unique(v.reshape(len(v),-1),axis=0)) for k,v in d.items()})

