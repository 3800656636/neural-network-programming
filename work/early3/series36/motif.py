from sensor import *
from collections import Counter
def rms(x):return float(x.square().mean().sqrt())
@torch.inference_mode()
def compress(s):
 d=np.load(f'raw/anonymous_{s}.npz')
 v=events(s,'feedback');ref=torch.from_numpy(d['feedback_pred']);net=get(s)
 items=[];choices=[]
 for k in [4,8,12,16,24]:
  c=torch.from_numpy(d[f'centers_{k}'])
  rec=torch.from_numpy(d[f'rec_{k}_feedback'])
  words,counts=np.unique(d[f'ids_{k}_discover'],axis=0,return_counts=True)
  variation=rms(rec-ref);error=rms(ref-v[:,2])
  item=dict(seed=s,k=k,chains=len(words),recRMSE=variation,modelRMSE=error,passTest=int(variation<=error),nextRMSE=rms(rec-v[:,2]))
  items.append(item)
  if variation<=error:choices.append((k,words,counts,c))
 if not choices:raise ValueError('no candidate within self-prediction noise floor')
 k,words,counts,c=choices[0]
 # IDs of each three-tick occurrence. Grouping is on the native symbol sequence only.
 codebook={tuple(p):i for i,p in enumerate(words)}
 out=dict(k=k,words=words,counts=counts,centers=c)
 for name in ['discover','feedback','held']:
  arr=d[f'ids_{k}_{name}']
  ident=np.array([codebook.get(tuple(p),-1)for p in arr])
  out[name]=ident
  if np.any(ident==-1):raise ValueError('unseen motif')
 p=d['discover_all'];param=torch.from_numpy(np.stack([p[out['discover']==j].mean(0)for j in range(len(words))]))
 # Relative motion signatures via actual writes in fresh contexts, no external state labels.
 inp=v[:,:2]
 result=torch.stack([net(inp,program=cand[None].expand(len(v),-1,-1)) for cand in param])
 effect=(result-inp[None,:,1]).mean(1)
 # Aggregate losses for all possible decoded messages on each anonymous symbol group.
 loss=(result-v[None,:,2]).square().mean(2)
 cost=torch.stack([loss[:,out['feedback']==j].mean(1)for j in range(len(words))])
 out.update(param=param,effect=effect,loss=cost)
 # Ablations at the proposal level.
 zero=torch.zeros_like(param);x=events(s,'held')
 a=torch.from_numpy(out['held'])
 intv=[]
 for tag,vec in [('original',None),('zero',zero),('last_only',param*torch.tensor([0,0,1.])[None,:,None]),('one_mean',param.mean(1,keepdim=True).expand_as(param)),('reversed',param.flip(1)),('full',param)]:
  y=net(x[:,:2],program=None if vec is None else vec[a])
  intv.append(dict(seed=s,mode=tag,n=len(x),k=k,motifs=len(words),rms=rms(y-x[:,2])))
 atomicnp(f'raw/motif_{s}.npz',**out)
 print(s,k,len(words),np.round(np.linalg.norm(cpu(effect),axis=1),3),flush=True)
 return items,intv
if __name__=='__main__':
 items=[];iv=[]
 for s in seeds:
  p,q=compress(s);items+=p;iv+=q
 dump('summary/C_motif.csv',items);dump('summary/B_motif_intervention.csv',iv)
