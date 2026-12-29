"""Discover directed functional dependencies between rounds, then intervene on a mediator.
Cluster IDs depend on the network. Proposals are assigned under the unedited computation.
All counterfactuals copy only an internal value; actuator input is unchanged in the tested run.
"""
from models import *
from offline_stats import conf,savecsv
def examples(training):
 out=[]
 for t in (['bowl','close']if training else ['combo']):
  for i in range(40 if training else 50):
   z,u=get(t,i)
   n=3 if training else 6
   js=torch.as_tensor(((np.arange(n)+.5)*(len(z)-3)/n).astype('int64'),device=z.device)
   out.append((z[js[:,None]+torch.arange(3,device=z.device)],u[js[:,None]+torch.arange(3,device=z.device)]))
 return [torch.cat(items)for items in zip(*out)]
def change(m,x,a,mask_all=None):
 p,v,*_=m(x,a)
 rev=a.clone();rev[:,-1,:,:3]*=-1.
 p1,v1,*_=m(x,rev)
 return p[:,-1],v,p1[:,-1],v1
def donor(v,g,mask,r,i):
 valid=mask[:,r]==i
 h=g[:,r]-v[:,r];power=h.square().mean(-1)
 # At most 32 proposals. Deterministic energy ranking is local to the source.
 ix=power.masked_fill(~valid,-1).topk(32).indices
 keep=valid & torch.zeros_like(valid).scatter_(1,ix,True)
 return h*keep[...,None],keep
def traverse(m,x,a,r,delta,baseline=None,block=None):
 def edit(t,h):
  if t==r:return h+delta
  if t==r+1 and block is not None:return torch.where(block[...,None],baseline[:,t],h)
  return h
 return m(x,a,edit)[:2]
def values(x):return x.float().square().mean((1,2))
@torch.inference_mode()
def discover(key,m,D):
 X,A=examples(True);rec=[]
 for x,a in zip(X.split(12),A.split(12)):
  p,v,q,g=change(m,x,a);cid=assign(v,D)//36
  cols=[]
  for r in range(4):
   for i in range(5):
    delta,on=donor(v,g,cid,r,i)
    pred,h=traverse(m,x,a,r,delta)
    j=F.one_hot(cid[:,r+1],5)
    response=(h[:,r+1]-v[:,r+1]).square().mean(-1)
    share=(response[...,None]*j).sum(1)
    cols.append(torch.cat([on.sum(1,keepdim=True),values(delta)[:,None],values(pred[:,-1]-p)[:,None],share],1))
  rec.append(torch.stack(cols,1).cpu().numpy())
 mean=np.concatenate(rec).mean(0).reshape(4,5,8)
 # Select the source with the largest actual effect on final prediction, then its most affected downstream group.
 r,i=np.unravel_index(mean[:,:,2].argmax(),(4,5));j=int(mean[r,i,3:].argmax())
 obj=dict(sha=digest(m),key=key,round=int(r),source=int(i),target=int(j),mean=mean)
 dump(M/f'path_{key}.json',obj)
 print('Locked path',key,int(r)+1,int(i)+1,'->',j+1,mean[r,i].round(8),flush=True)
 return int(r),int(i),j
@torch.inference_mode()
def confirm(key,m,D,r,i,j):
 X,A=examples(False);rec=[]
 for x,a in zip(X.split(12),A.split(12)):
  p,v,q,g=change(m,x,a);cid=assign(v,D)//36
  delta,on=donor(v,g,cid,r,i)
  clean,h=traverse(m,x,a,r,delta);target=cid[:,r+1]==j
  wrong,_=traverse(m,x,a,r,delta.roll(53,1))
  reset,_=traverse(m,x,a,r,delta,v,target)
  other=[]
  for k in [17,45,79,103,128]:
   shifted,_=traverse(m,x,a,r,delta,v,target.roll(k,1))
   other.append(values(shifted[:,-1]-p))
  inside=(h[:,r+1]-v[:,r+1]).square().mean(-1)
  assert torch.allclose(h[:,:r],v[:,:r],atol=1.e-7,rtol=1.e-5)
  rec.append(torch.stack([on.sum(1),target.sum(1),values(q-p),values(clean[:,-1]-p),values(wrong[:,-1]-p),values(reset[:,-1]-p),torch.stack(other).mean(0),inside.sum(1),(inside*target).sum(1)],1).cpu().numpy())
 z=np.vstack(rec).astype('d').reshape(50,6,9).mean(1);s,t,total,source,wrong,restore,ctrl,ev,ej=z.T
 assert np.min(source)>0 and np.min(ev)>0
 cab=dict(active_sites=float(s.mean()),target_sites=float(t.mean()),target_energy=conf(ej/ev),relative_output=conf(source/total),intervention=conf(source),wrong_site=conf(wrong),
          fraction_removed=conf(1-restore/source),shuffled_removed=conf(1-ctrl/source),difference=conf((ctrl-restore)/source),directed_gain=conf(source-wrong))
 dump(R/f'mediation_{key}.json',cab)
 savecsv(R/f'mediation_{key}.csv',[dict(episode=h,**dict(zip(['src','dst','full','written','wrong','restore','random','energy','received'],row)))for h,row in enumerate(z)])
 print(key,'test',[(k,round(float(x['mean']),6))for k,x in cab.items()if type(x)==dict],flush=True)
def run(key):
 m=model(key);D=centers(key,m);sha=digest(m)
 r,i,j=discover(key,m,D);confirm(key,m,D,r,i,j)
 assert digest(m)==sha
if __name__=='__main__':
 for k in 'AB':run(k)
