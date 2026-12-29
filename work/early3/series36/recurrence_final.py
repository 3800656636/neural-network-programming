# Blind discovery via self-rollouts. No reference simulator, outcomes, coordinate decoding or operation names in discovery or execution.
import torch,numpy as np
from scipy.cluster.vq import kmeans2
torch.set_num_threads(1)
def gap(p,q):return (p-q).square().mean(-1).sqrt()
def cluster(x):
 scale=x.numpy().reshape(-1,1)
 a,_=kmeans2(scale,np.quantile(scale,[.15,.85])[:,None],iter=20,minit='matrix')
 return float(a.mean())
def trace(call,state,n=10,action=None,repeat=1):
 out=[];st=state
 for i in range(n+1):
  after,p=call(st,action if i<repeat else None)
  out.append(p)
  if i<n:st=after
 return st,out
def probe(blackbox,state,count):
 blank=blackbox.forward
 st,L=trace(blank,state)
 delta=torch.stack([gap(L[0],p)for p in L[1:]])
 median=delta.flatten(1).median(1).values
 # First near-universal recurrence and first strong partial recurrence.
 typical=float(median.max())
 strict=(delta<.08*typical).flatten(1).float().mean(1)
 cycle=int(torch.argmax(strict))+1
 lower=delta[:cycle-1].flatten(1).quantile(.2,1)
 small=int(lower.argmin())+1
 consistency=torch.stack([gap(L[t+small],L[t])for t in range(cycle-small)]).mean(0)
 threshold=cluster(consistency)
 quick=consistency<threshold
 tables=[];stats=[]
 for u in blackbox.keys:
  a,zz=trace(blank,state,cycle,u)
  # A second run with two identical invocations of u at the same address.
  b,ww=trace(blank,state,2,u,2)
  twice=gap(ww[-1],L[0])
  changed=gap(zz[-1],L[cycle]).argmax(1)
  fast=torch.stack([gap(zz[t+small],zz[t])for t in range(1,cycle-small+1)]).mean(0)<threshold
  flip=((fast!=quick)[torch.arange(count),changed]).float().mean()
  # Count recovery across all slots to avoid leaking the selected location to the analyzer.
  selfsim=twice.mean(1).mean()
  tables.append((a,zz[-1],changed))
  stats.append((float(selfsim),float(flip)))
 alt=np.array(stats)
 # Repeating reversal twice restores each targeted velocity and phase. Other objects do move.
 reverse=int(alt[:,0].argmin());alt[reverse,1]=-1
 switch=int(alt[:,1].argmax())
 # A few cases can be aliased by imperfect model behavior. Store all entries rather than choosing by later labels.
 rstate,r,loc=tables[reverse];_,v,_=tables[switch]
 both,joined=trace(blank,rstate,cycle,blackbox.keys[switch])
 row=torch.arange(count)
 keys=L[0][row,loc]
 targets=torch.stack([u[row,loc]for u in [L[cycle],v,r,joined[-1]]],1)
 flag=quick[row,loc]
 return dict(key=keys,write=targets,quick=flag,loc=loc,stats=torch.tensor(stats),cycle=cycle,short=small,threshold=threshold,fractions=strict,rev=reverse,swap=switch)
def lookup(p,db,n=4096,k=1):
 flat=p.reshape(-1,p.shape[-1])
 ks=db['key'][:n]
 v=[]
 for x in flat.split(256):
  d=ks.square().sum(1)[None]-2*x@ks.T
  v.append(d.topk(k,1,largest=False).indices)
 j=torch.cat(v).reshape(p.shape[0],p.shape[1],k)
 return j,(db['quick'][j].float().mean(2)>.5)
def pick(p,db,mode,loc,quick):
 w=db['write'];b,h,k=loc.shape
 if mode=='reverse':code=torch.full((b,h),2)
 elif mode=='switch':code=torch.full((b,h),1)
 elif mode in ('joint','blank','plain'):code=torch.full((b,h),3)
 elif mode=='and':code=quick.long()*quick.roll(-1,1).long()*3
 elif mode=='xor':code=(quick^quick.roll(-1,1)).long()*3
 elif mode=='copySpeed':code=(quick^quick.roll(-1,1)).long()
 elif mode=='wrongFast':code=(~quick.roll(-1,1)).long()*3
 else:code=quick.roll(-1,1).long()*3
 if mode=='blank':code=code*0
 get=w[loc,code[:,:,None]].mean(2)
 if mode=='randomDonor':get=get.roll(11,0)
 if mode=='firstOnly':
  dim=p.shape[-1]//3;get=torch.cat([get[:,:,:dim],p[:,:,dim:]],2)
 if mode=='lastOnly':
  dim=p.shape[-1]//3;get=torch.cat([p[:,:,:2*dim],get[:,:,2*dim:]],2)
 if mode=='identity':return p
 if mode=='blank':return get
 return torch.where((code!=0)[:,:,None],get,p)



