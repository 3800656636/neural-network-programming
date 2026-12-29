"""Align two independent transition corpora. No ground truth, hidden mapping or physical labels in this module."""
import numpy as np,csv,itertools
from pathlib import Path
from collections import defaultdict
from scipy.special import softmax
def dump(f,rows):
 with open(f,'w',encoding='utf-8-sig',newline='')as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def agg(rows,keys,metrics):
 d=defaultdict(list)
 for row in rows:d[tuple(row[k] for k in keys)].append(row)
 return [dict(**dict(zip(keys,t)),**{k:np.mean([float(a[k])for a in vals])for k in metrics},nUnits=len(vals)) for t,vals in d.items()]
seeds=range(6101,6109);sizes=[32,128,512,2048,8192]
per=np.array(list(itertools.permutations(range(8))),np.int16)
edges=(per[:,:,None]*8+per[:,None,:]).reshape(len(per),64).astype(np.int32)
def counts(x,k=8):
 return np.bincount(x[:-1].astype(int)*k+x[1:],minlength=k*k).reshape(k,k).astype(float)
def prob(c):
 x=c+.5
 return x/x.sum(-1,keepdims=True)
def mi(c):
 # Mutual information of two binary events, presence of node i at t and node j at the next step.
 p=(c+.5)/(c+.5).sum();a=p.sum(1,keepdims=True);b=p.sum(0,keepdims=True)
 out=0
 for o,i,j in [(p,a,b),(a-p,a,1-b),(b-p,1-a,b),(1-a-b+p,1-a,1-b)]:out=out+o*np.log(o/(i*j))
 return .5*(out+out.T)
def read_side(s):
 data=np.load(f'data/stories_{s}.npz');out={};keys=np.unique(data['Chinese'])
 for name in data.files:
  x=data[name]
  out[name]=np.searchsorted(keys,x)if x.dtype.kind=='U'else x.astype(int)
 return keys,out
def cases():
 return {'shared':('Chinese','motion'),'independent':('other','motion'),'uniform':('uniform','uniformMotion'),'reverse':('Chinese','motion'),'half':('Chinese','drift')}
def design(a,b):
 pa=prob(a);pb=prob(b)
 # maximize likelihood on the observed sequence under the transition law estimated from text alone.
 freq=-((a.sum(1)[None,:]-b.sum(1)[per])**2).sum(1)
 # Distances invariant under permutation, so the best inner product minimizes squared error.
 bb=b.ravel()[edges]
 ll=bb@np.log(pa).ravel()
 dist=pb.ravel()[edges]@pa.ravel()
 mutual=mi(b).ravel()[edges]@mi(a).ravel()
 return [freq,mutual,dist,ll]
def run():
 rr=np.random.default_rng(733224)
 for s in seeds:
  names,d=read_side(s);modes=['freq','mutual','distance','likelihood']
  n=len(d['motion'])
  picks=np.empty((len(cases()),n,len(sizes),4,8),dtype='int8')
  gaps=np.empty((*picks.shape[:-1],))
  for i,bucket in enumerate(cases()):
   a,b=cases()[bucket]
   for j in range(n):
    for l,m in enumerate(sizes):
     ca=counts(d[a][j,:m+1]);cb=counts(d[b][j,:m+1])
     if bucket=='reverse':cb=cb.T
     for k,scores in enumerate(design(ca,cb)):
      # Break exact ties without using labels.
      h=rr.choice(np.flatnonzero(np.abs(scores-scores.max())<=1e-11))
      picks[i,j,l,k]=per[h];gaps[i,j,l,k]=scores[h]-np.partition(scores,-2)[-2]
   print(s,bucket,flush=True)
  np.savez_compressed(f'raw/unaligned_{s}.npz',modes=modes,names=names,sizes=sizes,groups=list(cases()),picks=picks,gap=gaps)
if __name__=='__main__':run()
