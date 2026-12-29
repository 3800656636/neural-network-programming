"""Stronger matching when the learned dictionary has to implement both entire word relations."""
from thirty_complete import partitions,parts,local,Unfinished
from functools import lru_cache
import numpy as np,itertools
@lru_cache(maxsize=256)
def closure(n,S):
 W=len(S[0]);mark=np.zeros(W,bool);blocks=[]
 for i in range(W):
  if mark[i]:continue
  stack=[i];mark[i]=True;B=[]
  while stack:
   q=stack.pop();B.append(q)
   for t in S:
    v=t[q]
    if not mark[v]:mark[v]=True;stack.append(v)
  if len(B)<=n:blocks.append(B)
 # Directed forward reachability is a partition as both tables are permutations.
 all=[]
 def choose(i,rem,x):
  if len(all)>2000:raise Unfinished
  if not rem:all.append(x);return
  for j in range(i,len(blocks)):
   if len(blocks[j])<=rem:choose(j+1,rem-len(blocks[j]),x+blocks[j])
 choose(0,n,[])
 arr=np.zeros((len(all),W),bool)
 for j,u in enumerate(all):arr[j,u]=True
 return arr
def covers(n,T):
 return closure(n,(tuple(T[0].tolist()),tuple(T[1].tolist())))
def search(n,r,G,T,allow=None,extra=(),limit=2):
 if allow is None:allow=covers(n,T)
 if not len(allow):return []
 p=partitions(n,r)
 if p is None:return []
 tag,col,E=p
 jobs=[]
 for group,es in parts(n,E):
  cand,ids,sign=local(n,group,es,tag,col,G,T)
  if not len(cand):return []
  same=allow[:,cand[:,ids]].all(2)
  if not same.any():return []
  jobs.append((cand,ids,[i+n for i in sign],same))
 jobs.sort(key=lambda x:(len(x[0]),-len(x[1])))
 valid=set(np.flatnonzero(np.stack([job[-1].any(1)for job in jobs]).all(0)))
 if not valid:return []
 q=np.full(n+tag.max()+1,-1,'i2');out=[];used=np.zeros(len(G),bool)
 calls=0
 def join(i,dom):
  if len(out)>=limit:return
  nonlocal calls
  calls+=1
  if calls>20000:raise Unfinished
  if i==len(jobs):
   ans=q[:n].copy()
   if any(B[A[ans[a]],ans[b]]!=ans[c] for A,B,a,b,c in extra):return
   if not len(out)or not np.array_equal(out[-1],ans):out.append(ans)
   return
  choice,ids,sig,same=jobs[i]
  pin=[a for a in sig if q[a]>=0]
  fresh=[a for a in sig if q[a]<0]
  ok=same[dom]&~used[choice[:,ids]].any(1)
  if pin:ok&=(choice[:,pin]==q[pin]).all(1)
  index=ids+fresh
  for v in choice[ok]:
   if len(out)>=limit:return
   q[index]=v[index];used[v[ids]]=True
   join(i+1,dom)
   used[v[ids]]=False;q[index]=-1
 for dom in sorted(valid):
  join(0,dom)
  if len(out)>=limit:break
 for y in out:
  a,b,c=np.array(r,dtype=int).reshape(-1,3).T
  assert len(np.unique(y))==n and (T[G[y[a]],y[b]]==y[c]).all()
  assert np.isin(T[:,y],y).all()
 return out
def closed(n,triples,G,T,allow=None):
 try:u=search(n,triples,G,T,allow)
 except Unfinished:return -1,[]
 return len(u),u
def test():
 r=np.random.default_rng(917622)
 n=5;w=9;items=np.array(list(itertools.permutations(range(w),n)))
 k=np.zeros(3,int)
 for j in range(400):
  g=r.integers(2,size=w)
  per=np.empty((2,w),int)
  while True:
   for b in (0,1):per[b]=np.r_[r.permutation(n),n+r.permutation(w-n)]
   if (per[0]!=per[1]).all():break
  order=r.permutation(w);T=order[per[:,np.argsort(order)]];G=g[np.argsort(order)]
  a,b=r.integers(n,size=(2,r.integers(n*n)))
  c=per[g[a],b]
  if j%3==0 and len(c):c[r.integers(len(c))]=r.integers(n)
  true=items[(T[G[items[:,a]],items[:,b]]==items[:,c]).all(1)]
  true=true[(np.sort(T[:,true],axis=2)==np.sort(true,axis=1)[None]).all((0,2))]
  num,y=closed(n,list(zip(a,b,c)),G,T)
  assert num==min(len(true),2)and (num!=1 or np.array_equal(y[0],true[0]))
  k[num]+=1
 print('exact',k,flush=True)
if __name__=='__main__':test()

