"""Offline DROID experiment. C received future prediction training on view 1 episodes 0:70.
No object/contact labels, no test selection/tuning. Vision-only inference at every sample;
motor events localize anonymous transitions for the action-guided arm of discovery only.
"""
from registry import *
import numpy as np
from real_index import data,root
from base import torch,tensors,Program,digest
from holding import selector,bit
from field import real_model
def frames(ep,k):
 with np.load(root/f'{k}{ep}.npz')as f:return f['x']
def events(k,split):
 rows=read(P/f'episodes_{split}.json');a=[];keys=[]
 for row in rows:
  if split=='fit' and row['start']==0:continue
  y=frames(row['ep'],k)
  for field in ['pre','t']:
   j=(row[field]-1)//4
   assert j>=2 and j<len(y)
   a.append(y[j-2:j+1]);keys.append(row['id']+':'+field)
 return tensors(np.stack(a)),keys
def evaluate(m,x,intervention=None):
 # Exactly the same neutral action in every sample. No action/state history.
 a=x.new_zeros((len(x),3,4,7))
 p,v,g,s=m(x,a,intervention);return p[:,-1],v,g[...,1],s
def collection(m,x):return tuple(torch.cat(v) for v in zip(*(evaluate(m,a)for a in x.split(10))))
def stream(m,k):
 # Full training episode streams for autonomous gate discovery. No action indexing.
 values=[];ix=[]
 for i in range(70):
  x=frames(i,k)
  t=tensors(x[np.arange(len(x)-2)[:,None]+np.arange(3)])
  gates=torch.cat([evaluate(m,h)[2][:,-1]for h in t.split(12)])
  values.append(gates);ix.extend([i]*len(t))
 return torch.cat(values),np.array(ix)
def discover(g,ix):
 # Find bistable native comparator logits. Require within-episode changes and consistency
 # of the initial state across recordings. No word labels, event timing or paired images.
 v=torch.logit(g.clamp(1e-6,1-1e-6));mu=v.mean(0)
 for _ in range(14):
  b=v>mu;hi=(v*b).sum(0)/b.sum(0).clamp_min(1);lo=(v*~b).sum(0)/(~b).sum(0).clamp_min(1)
  mu=(hi+lo)/2
 b=v>mu
 init=b[np.r_[True,np.diff(ix)!=0]].float().mean(0)
 frac=b.float().mean(0)
 # Objective: variance explained by two states, coverage conditional on varying within episodes.
 var=(hi-lo).square()*frac*(1.-frac)/v.var(0).clamp_min(1e-6)
 occ=torch.stack([b[ix==k].float().mean(0)for k in np.unique(ix)])
 score=var*torch.minimum(occ,1-occ).mean(0)*(init-frac).abs()
 j=int(score.argmax());return dict(at=[j],sign=1 if init[j]<.5 else -1,center=float(mu[j]),scale=float((hi[j]-lo[j])*.5),unsup=float(score[j]))
def gate_log(g):return torch.logit(g.clamp(1e-6,1-1e-6))
def named(v,g,s,d):
 return dict(blind=bit(gate_log(g[:,-1]),d['blind']),trigger=bit(gate_log(g[:,-1]),d['trigger']),neuron=bit(v[:,-1],d['neuron']),slot=bit(s,d['slot']))
@torch.inference_mode()
def fit(k):
 m=real_model();g_all,ix=stream(m,k)
 x,keys=events(k,'fit');p,h,g,s=collection(m,x)
 y=torch.arange(len(x),device='cuda')%2==1
 d=dict(sha=digest(m),blind=discover(g_all,ix),trigger=selector(gate_log(g[:,-1]),y),neuron=selector(h[:,-1],y),slot=selector(s,y))
 for name in ['trigger','blind']:
  j=d[name]['at'][0]
  # Clusters defined by the sign of this frozen coordinate. Counterfactual
  # upstream donors later taken ONLY from this training set.
  q=bit(gate_log(g[:,-1]),d[name])>0
  assert q.any()and (~q).any()
  d[name+'_donors']=torch.stack([h[~q,3,j].mean(0),h[q,3,j].mean(0)]).tolist()
 save(M/f'droid_{k}.json',d)
 print('locked',k,d['blind'],d['trigger'],len(keys),flush=True)
@torch.inference_mode()
def score(k):
 d=read(M/f'droid_{k}.json');m=real_model();assert d['sha']==digest(m)
 x,keys=events(k,'test');p,h,g,s=collection(m,x)
 v=named(h,g,s,d);out={k:r.cpu().tolist()for k,r in v.items()}
 for name in ('trigger','blind'):
  j=d[name]['at'][0];q=(v[name]>0).long()
  delta=tensors(d[name+'_donors'])[1-q]-h[:,3,j]
  for mode in ['swap','remote','channel']:
   val=delta if mode!='channel'else delta.roll(79,1);a=(j+53)%144 if mode=='remote'else j
   ids=torch.full((len(val),1),a+432,dtype=torch.long,device='cuda')
   l=[]
   for i in range(0,len(x),10):
    ad=ids[i:i+10];program=Program(ad,val[i:i+10,None],ad.float()*0+1)
    l.append(evaluate(m,x[i:i+10],program)[2][:,-1])
   out[name+'_'+mode]=bit(gate_log(torch.cat(l)),d[name]).tolist()
 save(R/f'real_output_{k}.json',dict(keys=keys,scores=out))
if __name__=='__main__':
 for k in ('ep','wrist'):fit(k);score(k)
