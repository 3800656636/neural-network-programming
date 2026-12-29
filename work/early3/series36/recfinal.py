from atrain import *
from recurrence_final import probe,lookup,pick
from relate import agg
class Machine:
 def __init__(self,m,n,s):
  self.net=m
  self.order=torch.randperm(3,generator=cg(4616714+s))+1;self.keys=list(range(3))
  self.n=n;self.q=torch.zeros(n,2,dtype=torch.long)
  self.q[:,0]=torch.randint(4,(n,),generator=cg(571082+s))
 def forward(self,st,k=None,replay=None):
  q=self.q.clone() if len(st[0])==self.n else torch.zeros(len(st[0]),2,dtype=torch.long)
  q[:,1]=0 if k is None else self.order[k]
  x,c=encode(*st,q)
  if replay is None:
   y,p,_=self.net(x,c,trace=True)
   p=p.transpose(1,2).flatten(2)
  else:
   w=replay.reshape(len(x),4,3,-1)
   y=self.net(x,c,patch=lambda i,u:w[:,:,i]);p=None
  return (st[0],st[2],y.argmax(2)),p
def evaluation(st,mode):
 v=(st[2]-st[1]+4)%8-4;fast=v.abs()==2
 if mode in ['reverse','switch','joint']:take=torch.ones_like(fast)
 elif mode=='and':take=fast&fast.roll(-1,1)
 elif mode in ['xor','copySpeed']:take=fast^fast.roll(-1,1)
 elif mode=='blank':take=torch.zeros_like(fast)
 else:take=fast.roll(-1,1)
 w=v.sign()*(3-v.abs())
 if mode=='reverse':w=-v
 elif mode not in ['switch','copySpeed']:w=-w
 y=(st[2]+torch.where(take,w,v))%8
 return fast,take,(st[0],st[2],y)
@torch.inference_mode()
def study(s,name,net,tag='rec3',N=4096,M=2048):
 st=states(N,11346761+s)
 box=Machine(net,N,s)
 f=Path(f'raw/{tag}_{name}_{s}.npz')
 if not f.exists():
  db=probe(box,st,N)
  atomicnp(f,**db)
 else:db={k:torch.tensor(v) for k,v in np.load(f).items()}
 # All program candidates have already been chosen without physical coordinates or labels.
 ref0=(st[0]==box.q[:,:1]).long().argmax(1)
 fast,_,_=evaluation(st,'switch')
 dbinfo=dict(name=name,seed=s,full=int(db['cycle']),short=int(db['short']),revID=int(box.order[db['rev']]),switchID=int(box.order[db['swap']]),address=float((db['loc']==ref0).float().mean()),fast=float((db['quick']==fast[torch.arange(N),ref0]).float().mean()))
 test=states(M,54112663+s)
 xx,p=box.forward(test)
 rows=[];collect={}
 for n,k in [(N,1),(N,8),(1024,1),(256,1),(64,1)]:
  ix,flag=lookup(p,db,n,k);truth=evaluation(test,'condition')[0]
  for mode in (['condition','joint','switch','reverse','copySpeed','xor','and','blank','wrongFast','randomDonor','identity','firstOnly','lastOnly'] if n==N and k==1 else ['condition']):
   prog=pick(p,db,mode,ix,flag)
   actual,_=box.forward(test,replay=prog)
   _,scope,ref=evaluation(test,mode)
   correct=actual[2]==ref[2]
   anyaction=scope.any(1)
   keep=((actual[2]==xx[2])|scope).all(1)
   exact=[correct.all(1)]
   long=mode=='condition'
   if long:
    for it in range(7):
     _,pp=box.forward(actual)
     ii,ff=lookup(pp,db,n,k)
     actual,_=box.forward(actual,replay=pick(pp,db,mode,ii,ff))
     _,_,ref=evaluation(ref,mode)
     exact.append((ref[2]==actual[2]).all(1))
   collect[f'{mode}_{n}_{k}']=torch.stack(exact)
   rows.append(dict(name=name,seed=s,mode=mode,n=n,k=k,speed=(flag==truth).float().mean().item(),first=float(exact[0].float().mean()),changed=float(exact[0][anyaction].float().mean())if anyaction.any()else -1,keep=float(keep.float().mean()),step8=float(torch.stack(exact).all(0).float().mean())if long else -1))
 print(dbinfo,[round(r['first'],4)for r in rows],flush=True)
 atomicnp(f'raw/{tag}_test_{name}_{s}.npz',**collect)
 return dbinfo,rows
def run():
 meta=[];rows=[]
 for s in S:
  for name in ['replace','full']:
   m=getnet(name,s);initial=digest(m)
   r,v=study(s,name,m)
   assert digest(m)==initial
   meta.append(r);rows+=v
 dump('summary/B3_discovery3.csv',meta)
 dump('summary/B3_rec3_seed.csv',rows)
 dump('summary/B3_rec3.csv',agg(rows,['name','mode','n','k'],list(rows[0])[5:]))
if __name__=='__main__':run()



