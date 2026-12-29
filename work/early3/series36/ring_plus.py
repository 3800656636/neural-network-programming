# A / E3. Native program-aware temporal prediction, four independently moving objects with shuffled order.
from base36 import *
torch.set_num_threads(2)
S=[4501,4502,4503];BUDGET=28000
def cg(n):return torch.Generator().manual_seed(int(n))
def one(x,n):return torch.eye(n)[x]
def states(n,seed):
 g=cg(seed);ids=torch.rand(n,4,generator=g).argsort(1)
 x=torch.randint(8,(n,4),generator=g)
 v=torch.tensor([-2,-1,1,2])[torch.randint(4,(n,4),generator=g)]
 return ids,(x-v)%8,x
def commands(n,seed,L=1,hold=False):
 g=cg(seed);addr=torch.randint(4,(L,n),generator=g);inst=torch.randint(4,(L,n),generator=g)
 if hold:inst=(addr+1)%3+1
 return torch.stack([addr,inst],2)
def encode(ids,prev,pos,q):
 return torch.cat([one(ids,4),one(prev,8),one(pos,8)],2),torch.cat([one(q[:,0],4),one(q[:,1],4)],1)
def world(ids,prev,x,q):
 v=(x-prev+4)%8-4
 # Commands: ordinary motion, reverse direction, switch speed, take the velocity of the next identity.
 use=ids==q[:,:1];op=q[:,1,None]
 source=v.gather(1,ids.argsort(1).gather(1,(q[:,:1]+1)%4))
 new=torch.where(op==1,-v,torch.where(op==2,v.sign()*(3-v.abs()),torch.where(op==3,source,v)))
 return (x+torch.where(use,new,v))%8
def corpus(seed,n=32768):
 s=states(n,21000+seed);q=commands(n,22000+seed)[0]
 x,c=encode(*s,q);target=world(*s,q)
 mask=s[0]==q[:,:1]
 return x,c,target,mask
class Regular(nn.Module):
 def __init__(self,net,h):
  super().__init__();self.net=net
  if net=='mlp':self.ff=nn.Sequential(nn.Linear(88,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,32))
  if net=='cnn':self.ff=nn.Sequential(nn.Conv1d(28,h,3,padding=1),nn.SiLU(),nn.Conv1d(h,h,3,padding=1),nn.SiLU(),nn.Conv1d(h,8,1))
  if net=='gru':self.ff=nn.GRU(28,h,batch_first=True,bidirectional=True);self.out=nn.Linear(h*2,8)
  if net=='transformer':
   self.emb=nn.Linear(28,h);self.key=nn.Linear(h,3*h)
   self.att=nn.Linear(h,h);self.mix=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,h*2),nn.GELU(),nn.Linear(h*2,h))
   self.norm=nn.LayerNorm(h);self.out=nn.Linear(h,8)
 def forward(self,x,c):
  if self.net=='mlp':return self.ff(torch.cat([x.flatten(1),c],1)).view(-1,4,8)
  z=torch.cat([x,c[:,None].expand(-1,4,-1)],-1)
  if self.net=='cnn':return self.ff(z.transpose(1,2)).transpose(1,2)
  if self.net=='gru':return self.out(self.ff(z)[0])
  y=self.emb(z)
  a,k,v=self.key(self.norm(y)).chunk(3,-1)
  y=y+self.att(F.scaled_dot_product_attention(a,k,v))
  return self.out(y+self.mix(y))
class Native(nn.Module):
 def __init__(self,h,d=32,steps=3,slots=4,regs=2,layers=2,comp=True,mem='dual',address=True,gate=True,history=True,interaction='force',gain=1.,tied=True):
  super().__init__()
  self.tied=tied
  self.clean=interaction=='none' or mem=='shared'
  self.kind=interaction;self.comp=comp;self.mem=mem;self.gate=gate;self.history=history;self.addr=address
  self.k=steps;self.d=d;self.s=slots;self.r=regs;self.layers=layers;self.gain=gain
  self.low=nn.Linear(20,d)
  self.depth=nn.ModuleList([nn.Sequential(nn.Linear(d,d),nn.SiLU(),nn.Linear(d,d)) for i in range(layers-1)])
  self.key=nn.Linear(d,d);self.val=nn.Linear(d,d)
  self.slot=nn.Parameter(torch.randn(1,slots,d)*.2);self.query=nn.Linear(d,d)
  if interaction!='none':self.program=nn.Linear(8,d*regs if mem!='shared' and address else d)
  if not address or mem=='shared':self.r=1
  if self.clean or regs==1:address=False;self.addr=False
  width=1+(1 if history else 0)+(0 if self.clean or interaction in ('add','replace','only','erase') else (1 if interaction=='concat' else 2))
  if address:self.ask=nn.Linear(d,d)
  self.norm=nn.LayerNorm(d)
  # Each independent register is written before the first inference tick, reused without external refeeding.
  self.update=nn.Sequential(nn.Linear(d*width,h),nn.SiLU(),nn.Linear(h,d*(2 if gate else 1)))
  self.read=nn.Sequential(nn.Linear((3 if slots==4 and tied else 2)*d,d),nn.SiLU(),nn.Linear(d,8))
  if slots>1:self.pick=nn.Linear(d,d)
 def forward(self,x,c,trace=False,patch=None):
  d=self.d;low=self.low(x);src=[low]
  for layer in self.depth:src.append(src[-1]+layer(src[-1]))
  h=self.slot.expand(len(x),-1,-1)
  if self.s==4 and self.tied:h=h+low
  if self.kind!='none':prog=self.program(c).reshape(-1,self.r,d)
  if self.mem=='shared':h=h+prog.mean(1,keepdim=True)
  origin=h;states=[];decisions=[]
  for i in range(self.k):
   if not self.history:h=origin
   view=src[round(i*(len(src)-1)/max(1,self.k-1))] if self.mem=='hier' else src[-1]
   key=self.key(view);v=self.val(view)
   q=self.query(h);a=q@key.transpose(1,2)/math.sqrt(d)
   if self.comp:
    g=a.softmax(1);att=g/g.sum(2,keepdim=True).clamp_min(1.e-6)
   else:att=a.softmax(2)
   msg=att@v
   parts=[h] if self.history else []
   if self.clean:parts.append(msg)
   else:
    if self.mem=='pulse' and i>0:r=torch.zeros_like(msg)
    elif self.addr:r=F.scaled_dot_product_attention(self.ask(h),prog,prog)
    else:r=prog.mean(1,keepdim=True).expand_as(h)
    if self.kind=='bi':prog=prog+F.scaled_dot_product_attention(prog,h,h)
    if self.kind=='add':parts.append(r+msg)
    elif self.kind in ['replace','erase']:parts.append(r if i==0 else msg);msg=msg*0 if i==0 else msg
    elif self.kind=='only':parts.append(msg*r);msg=msg*0
    elif self.kind=='concat':parts.extend([msg,r])
    else:parts.extend([msg,r,msg*r])
   context=h if self.history else h*0
   update=self.update(torch.cat(parts,-1))
   if self.gate:
    value,accept=update.chunk(2,-1)
    level=torch.sigmoid(accept)*self.gain
   else:value=update;level=1.
   p=self.norm(value+msg)
   if self.kind=='erase' and i==0:p=r;level=1.0
   if patch is not None:p=patch(i,p)
   h=context+level*(p-context)
   if trace:
    states.append(p);decisions.append(h)
  focused=F.scaled_dot_product_attention(self.pick(low),h,h) if self.s>1 else h.expand(-1,4,-1)
  logits=self.read(torch.cat([low,focused,h] if self.s==4 and self.tied else [low,focused],-1))
  return (logits,torch.stack(states,1),torch.stack(decisions,1)) if trace else logits
def conf():
 d={k:dict(net=k)for k in ['mlp','cnn','gru','transformer']}
 d.update(state=dict(mem='pulse',comp=False),competition=dict(mem='pulse'),dual=dict(comp=False),full=dict(),
  shared=dict(mem='shared'),oneSlot=dict(slots=1,comp=False),separate=dict(regs=4,comp=False),hierarchy=dict(mem='hier'),
  noGate=dict(gate=False),noAddress=dict(address=False),noHistory=dict(history=False),
  noProgram=dict(interaction='none'),noForce=dict(interaction='concat'),add=dict(interaction='add'),
  once=dict(steps=1),slot8=dict(slots=8),slot16=dict(slots=16),slot32=dict(slots=32),r1=dict(regs=1),r4=dict(regs=4),r8=dict(regs=8),r16=dict(regs=16),L4=dict(layers=4,mem='hier'),L8=dict(layers=8,mem='hier'),L1=dict(layers=1,mem='hier'))
 d.update(dim32=dict(d=32),onlyProduct=dict(interaction='only'),replace=dict(interaction='replace'),bi=dict(interaction='bi'),slot2=dict(slots=2),slot4fair=dict(tied=False),noSkip=dict(comp=False,tied=False),passive={},sharedNoComp=dict(mem='shared',comp=False))
 for k in [2,4,8,16]:d['ticks'+str(k)]=dict(steps=k)
 for k in [8,16,64,128,256]:d['dim'+str(k)]=dict(d=k)
 for k in ['missing','noise','conflict','passive']:d[k]={}
 return d
def construct(name,h):
 v=conf()[name]
 return Regular(h=h,**v) if 'net' in v else Native(h=h,**v)
def build(name):
 # Local hidden width compensates for ablations. Report actual counts, capacity sweeps may exceed budget.
 with torch.random.fork_rng():
  lo=8;hi=640
  while lo<hi:
   mid=(lo+hi)//2
   if npar(construct(name,mid))<BUDGET:lo=mid+1
   else:hi=mid
  h=min([max(8,lo-1),lo],key=lambda i:abs(npar(construct(name,i))-BUDGET))
  if name.startswith('dim'):h=90
 return construct(name,h)



