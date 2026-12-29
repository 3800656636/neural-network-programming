"""Exact edge matching. Raw word-to-utterance labels are not read here."""
from stats36 import *
from words_only import graphs
from frozen_numpy import unit,dense
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from math import factorial
import time
i,j=np.triu_indices(10,1)
PANEL=(0,1,2,4,8,16,32,80)
def scale(A):
 v=A[...,i,j].astype(float)
 return unit(v-v.mean(-1,keepdims=True))

def blocks():
 seq=np.random.default_rng(80174521).permutation(10)
 items=itertools.permutations(seq.tolist())
 while True:
  part=np.array(list(itertools.islice(items,24576)),dtype='u1')
  if not len(part):return
  yield part
def cluster(x,seed):
 X=x.reshape(len(x),-1).astype(float)
 X=unit(X-X[:300].mean(0))
 best=np.inf
 for k in range(24):
  center,label=kmeans2(X[:300],10,iter=45,minit='++',seed=seed+k)
  score=((center[label]-X[:300])**2).mean()
  if score<best:
   best=score;centers=center
 d=cdist(X,centers)
 return X,d.argmin(1),centers

def trials():
 result=[]
 for fold in range(6):
  source=dense(f'raw/voiceNative_{fold}.npz')
  raw=dense(f'data/voiceArrays_{fold}.npz')
  for model,f,extension in [('self',source,''),('random',source,'_start'),('mel',raw,'')]:
   items=f['V'+extension]
   x,ids,centers=cluster(items,576140+fold*124)
   result.append(dict(fold=fold,model=model,items=x,ids=ids,centers=centers,A=f['A'+extension]))
 return result
def guides(cases):
 # Indirectly supervised comparison only. Source and target utterances never directly paired.
 C=[];labels=[]
 for case in cases:
  s=case['fold']
  src=np.load(f'raw/voicePseudo_{s}.npz')['exact4_0']
  tr=case['A'].reshape(len(src),-1).astype(float)
  tr=unit(tr-tr.mean(0))
  c=np.stack([tr[src==j].mean(0)for j in range(10)])
  C.append(cdist(c,c))
  labels.append(np.load(f'raw/voiceACal_{s}.npz')['self_both'])
 return np.stack(C),np.stack(labels)
def matrix(x):
 return np.stack([cdist(c['centers'],c['centers'])for c in x])
def match(A,src=None,groups=None,notes=None):
 # Use the same lexicographic randomization for every tie, independent of audio.
 cnt=len(A)
 cond=PANEL if groups is not None else (0,)
 if src is not None:
  assert len(A)==len(src)
 names=['free',*graphs()]+(['source']if src is not None else [])
 tar=scale(A).T.copy()
 L=list(graphs().values())
 if src is not None:L.extend(list(src))
 L=scale(np.stack(L))
 best=np.full((len(names),cnt,len(cond)),-np.inf)
 arg=np.full((*best.shape,10),-1,dtype='i1')
 num=np.zeros((cnt,len(cond)),dtype='int64')
 freq=np.zeros((cnt,len(cond),10,10),dtype='int64')
 counts=np.zeros_like(freq,dtype='i2')
 top=np.zeros_like(num)
 if groups is not None:
  for r in range(cnt):
   for h,m in enumerate(cond[1:],1):
    np.add.at(counts[r,h],(groups[r,:m],notes[r,:m]),1)
    a,b=linear_sum_assignment(-counts[r,h])
    top[r,h]=counts[r,h,a,b].sum()
 tri=np.zeros((10,10),dtype='u1')
 tri[i,j]=np.arange(len(i));tri[j,i]=tri[i,j]
 num[:,0]=factorial(10);freq[:,0]=factorial(9)
 tic=time.time()
 for it,p in enumerate(blocks()):
  u=tri[p[:,i],p[:,j]]
  score=np.empty((len(names),cnt,len(p)))
  score[0]=0
  for k in range(3):
   score[k+1]=(L[k][u]@tar).T
  if src is not None:
   for r in range(cnt):score[-1,r]=L[3+r][u]@tar[:,r]
  for r in range(cnt):
   def record(t,inds=None):
    q=score[:,r]if inds is None else score[:,r][:,inds]
    ix=q.argmax(1);v=q[np.arange(len(names)),ix]
    accept=v>best[:,r,t]+1e-11
    if accept.any():
     best[accept,r,t]=v[accept]
     arg[accept,r,t]=p[ix if inds is None else inds[ix]][accept]
   record(0)
   if len(cond)==1:continue
   value=np.zeros(len(p),dtype=np.int16)
   for h in range(1,len(cond)):
    delta=counts[r,h]-counts[r,h-1]
    for a in np.flatnonzero(delta.sum(1)):value+=delta[a,p[:,a]]
    valid,=np.where(value==top[r,h])
    if not len(valid):continue
    num[r,h]+=len(valid)
    freq[r,h]+=np.stack([np.bincount(v,minlength=10)for v in p[valid].T])
    record(h,valid)
  if it%48==0:print('permutations',it*24576,round(time.time()-tic,2),flush=True)
 assert (num>0).all()and(arg>=0).all()
 return dict(candidates=arg,score=best,count=num,frequency=freq,matched=top,graphs=np.array(names),asks=np.array(cond))
def run():
 cases=trials()
 ids=np.stack([v['ids']for v in cases])
 tag=np.array([x['model']for x in cases])
 folds=np.array([x['fold']for x in cases])
 primary=match(matrix(cases))
 # No source or target information in the first pass. Persist it before consulting any taught anchors.
 np.savez_compressed('raw/Vblind_text.npz',model=tag,fold=folds,ids=ids,**primary)
 S,Y=guides(cases)
 full=match(matrix(cases),S,ids,Y)
 assert np.array_equal(full['candidates'][:4,:,0],primary['candidates'][:,:,0])
 np.savez_compressed('raw/Vblind.npz',model=tag,fold=folds,ids=ids,**full)
 print('completed',len(cases),flush=True)
if __name__=='__main__':run()
