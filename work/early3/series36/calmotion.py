# Repeated observations, no known absolute motion, speed ratio or clean derivatives.
from teach_sensor import get,events,calibrate,seeds,draw_rules,atomicnp,parse,rules_text,digest
import numpy as np,torch
from pathlib import Path
torch.set_num_threads(1)
def index(net,obs,key):
 def locate(v):return torch.cdist(net(v,True)[1].flatten(1),key.flatten(1)).argmin(1)
 return torch.cat([locate(a[:,:2]) for a in obs.split(1024)])
def estimates(net,s,book):
 keys=torch.from_numpy(book['read'])
 out={}
 bank=[];labels=[]
 for name in ['feedback','discover','train']:
  a=events(s,name)
  bank.append((a[:,2]-a[:,0])/2);labels.append(index(net,a,keys))
  w=torch.cat(bank);z=torch.cat(labels)
  sizes=torch.bincount(z,minlength=8)
  avg=torch.stack([w[z==i].mean(0)for i in range(8)])
  out[name]=avg
 # If antipodes are present, estimate their common orientation symmetrically. This is a separate, explicit structural prior.
 neigh=torch.cdist(avg,-avg).argmin(1)
 assert torch.equal(neigh[neigh],torch.arange(8))
 out['anti']=(avg-avg[neigh])/2
 return out
def fixed_programs(s,start,net,key):
 hybrid=np.load(f'raw/hybrid_{s}.npz');proto=torch.tensor(np.load(f'raw/motif_{s}.npz')['param'])
 pred=torch.tensor(hybrid['pred']).long();flat=proto[pred.flatten()]
 # Unseen names under C3 are tested by actual writes on independent observations. Zero language labels in the runtime.
 idx=torch.arange(len(flat)).repeat_interleave(4)%len(start)
 w=flat.repeat_interleave(4,0)
 z=torch.cat([net(a,program=b)-a[:,1]for a,b in zip(start[idx].split(1024),w.split(1024))])
 atomicnp(f'raw/hybridwrite_{s}.npz',pred=z.reshape(*pred.shape,4,12),id=idx)
@torch.inference_mode()
def main():
 for s in seeds:
  f=f'raw/caldrift_{s}.npz'
  if Path(f).exists():continue
  net=get(s);sig=digest(net)
  book=np.load(f'models/teach_{s}.npz')
  name=book['keys'];key=torch.tensor(book['read'])
  initial=torch.from_numpy(np.load(f'data/fresh_{s}.npy'))
  fixed_programs(s,initial,net,key)
  mapping=index(net,initial,key)
  idx=torch.stack([torch.where(mapping==i)[0][:256]for i in range(8)],1).flatten()
  x=initial[idx];rule=draw_rules(256,561192)
  rule=parse(rules_text(name,rule),name)
  q=torch.tensor(np.repeat(rule,8,0)).long()
  rows=torch.arange(len(x))
  est=estimates(net,s,book)
  result=dict(names=name,index=idx,program=q,**{k+'_centroid':w for k,w in est.items()})
  banks={'old':torch.tensor(book['cal3']),'raw':est['anti']}
  for k,w in est.items():banks[k]=calibrate(net,torch.tensor(book['flow']),w,events(s,'feedback')[:1,:2])[-1]
  for k,b in banks.items():
   mem=b[q];h=x;trajectory=[x[:,1]]
   for j in range(128):
    if k!='raw':
     a=index(net,h,key);z=net(h,program=mem[rows,a])
    else:
     a=torch.cdist(h[:,1]-h[:,0],b).argmin(1);z=h[:,1]+mem[rows,a]
    trajectory.append(z);h=torch.stack([h[:,1],z],1)
   result[k+'_tr']=torch.stack(trajectory)
   result[k+'_value']=b
  atomicnp(f,**result)
  assert digest(net)==sig
  print('calibrate',s,flush=True)
if __name__=='__main__':main()

