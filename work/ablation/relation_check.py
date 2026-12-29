"""Diagnostics on the archived 8 sensors x 16 independent transition laws.
Same graph solver in every arm. No new simulator, human pairings or training.
"""
import os,sys,json,time,itertools
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.special import softmax
from scipy.cluster.hierarchy import linkage,fcluster
root=Path(__file__).resolve().parents[2]
out=root/'outputs'/'神经网络编程'/'补充消融'/'relations'
out.mkdir(exist_ok=True,parents=True)
src=root/'work/early3/series36'
os.chdir(src)
sys.path.insert(0,str(src))
import relate as R
from judge_relate import labels
P=R.per
E=R.edges
P4=np.array(list(itertools.permutations(range(4))))
E4=(P4[:,:,None]*4+P4[:,None,:]).reshape(-1,16)
def evidence(a,b):
 return b.ravel()[E]@np.log(R.prob(a)).ravel()
def setup(c,g):
 first=[]
 valid=np.ones(len(P),bool)
 for v in range(4):
  x,y=np.where(c==v)[0]
  first.append(x)
  valid&=(g[P[:,x]]==g[P[:,y]])
 ok=np.where(valid)[0]
 assert len(ok)==384
 table={tuple(row):i for i,row in enumerate(P4)}
 return ok,np.array([table[tuple(row)] for row in g[P[ok][:,first]]])
def guess(seed):
 keys,d=R.read_side(seed)
 data=np.load(f'raw/motif_{seed}.npz')
 c=np.unique([w[-1] for w in keys],return_inverse=True)[1]
 g=fcluster(linkage(data['effect'],method='complete',metric='cosine'),.05,'distance')-1
 ok,G=setup(c,g)
 result=[]
 def keep(label,n,v):
  result.append((label,n,P[v.argmax()].copy()))
 for text,motion in zip(d['Chinese'],d['motion']):
  for n in (128,512,8192):
   a=R.counts(text[:n+1]);b=R.counts(motion[:n+1])
   # Both symmetric methods are invariant to swapping graph direction.
   keep('sym_MI',n,R.mi(b).ravel()[E]@R.mi(a).ravel())
   keep('sym_counts',n,(b+b.T).ravel()[E]@(a+a.T).ravel())
   keep('reverse_directed',n,R.prob(b.T).ravel()[E]@R.prob(a).ravel())
   keep('unknown_time_likelihood',n,np.maximum(evidence(a,b),evidence(a,b.T)))
  A=R.counts(text)
  k4=R.counts(c[text],4)
  m4=R.counts(g[motion[:2049]],4)
  posterior=softmax(m4.ravel()[E4]@np.log(R.prob(k4)).ravel())
  prior=np.full(len(P),.1/len(P))
  prior[ok]+=.9*posterior[G]/16
  assert np.isclose(prior.sum(),1)
  for n in (32,128,512):
   score=evidence(A,R.counts(motion[2048:2049+n]))
   keep('fine_only',n,score)
   keep('groups_only',n,np.where(np.isin(np.arange(len(P)),ok),score,-np.inf))
   keep('inherit_coarse',n,score+np.log(prior))
   keep('flat_all_observations',n,evidence(A,R.counts(motion[:2049+n])))
 return keys,result
if __name__=='__main__':
 t=time.time()
 guesses={}
 for s in R.seeds:
  words,records=guess(s)
  guesses[s]=(words,records)
  print(s,round(time.time()-t,2),flush=True)
 np.savez_compressed(out/'guesses.npz',**{str(k):np.stack([x[-1] for x in v[1]]) for k,v in guesses.items()})
 scores=[]
 for s,(words,recs) in guesses.items():
  cn,ref,p=labels(s)
  assert np.array_equal(words,cn)
  for j,(mode,n,v) in enumerate(recs):
   scores.append(dict(seed=s,world=j//24,method=mode,n=n,word=float((ref==v).mean()),whole=int(np.array_equal(ref,v))))
 R.dump(out/'results.csv',scores)
 summary=R.agg(scores,['method','n'],['word','whole'])
 R.dump(out/'summary.csv',summary)
 for row in summary:print(*row.values())
