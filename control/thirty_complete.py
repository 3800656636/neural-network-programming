"""Exact identifiability for the two-branch permutation interface. Returns at most two distinct witnesses."""
import numpy as np,itertools,time
from collections import deque
class Unfinished(Exception):pass
def partitions(n,r):
 # Conditions on A can be partly inferred from observations that share B.
 rel=[[]for _ in range(n)]
 seen={};edges=[];unique=set()
 for a,b,c in r:
  j,w=seen.setdefault(b,(a,c))
  rel[j].append((a,int(w!=c)));rel[a].append((j,int(w!=c)))
  if (b,c)not in unique:edges.append((a,b,c));unique.add((b,c))
 tags=np.full(n,-1,int);color=np.zeros(n,int);m=0
 for root in range(n):
  if tags[root]>=0:continue
  q=deque([root]);tags[root]=m
  while q:
   a=q.popleft()
   for b,v in rel[a]:
    h=color[a]^v
    if tags[b]<0:color[b]=h;tags[b]=m;q.append(b)
    elif color[b]!=h:return None
  m+=1
 return tags,color,edges
def parts(n,edges):
 adj=[set()for _ in range(n)]
 for a,b,c in edges:adj[b].add(c);adj[c].add(b)
 seen=set()
 for i in range(n):
  if i in seen:continue
  group={i};q=[i]
  while q:
   for j in adj[q.pop()]:
    if j not in group:group.add(j);q.append(j)
  seen|=group
  yield group,[v for v in edges if v[1]in group]
def local(n,group,E,tag,col,G,T):
 # Encode an image for each word and a branch polarity for each equality component.
 W=len(G)
 image=np.full((n+tag.max()+1,W),-1,'i2')
 root=max(sorted(group),key=lambda v:sum(int(v==a or tag[v]==tag[a])+3*int(v==b or v==c)for a,b,c in E))
 image[root]=np.arange(W)
 image[n+tag[root]]=G^col[root]
 seen={root};pinned={tag[root]}
 inv=np.argsort(T,axis=1)
 while E:
  near=[q for q in E if q[1]in seen or q[2]in seen]
  a,b,c=max(near,key=lambda r:4*int(r[1]in seen and r[2]in seen)+2*int(tag[r[0]]in pinned)+int(tag[r[1]]in pinned)+int(tag[r[2]]in pinned))
  E.remove((a,b,c))
  z=tag[a]
  if z not in pinned:
   w=image.shape[1]
   if w>50000:raise Unfinished
   image=np.tile(image,(1,2));image[n+z,:w]=0;image[n+z,w:]=1
   pinned.add(z)
  u,v,lookup=(b,c,T) if b in seen else(c,b,inv)
  new=lookup[image[n+z]^col[a],image[u]]
  if v in seen:
   valid=image[v]==new
  else:
   valid=~(image[list(seen)]==new[None]).any(0)
   image[v]=new
   q=tag[v];sign=G[new]^col[v]
   if q in pinned:valid&=image[n+q]==sign
   else:pinned.add(q);image[n+q]=sign
   seen.add(v)
  image=image[:,valid]
  if not image.shape[1]:break
 return image.T,sorted(group),sorted(pinned)
def solve_inner(n,r,G,T):
 p=partitions(n,r)
 if p is None:return []
 tag,col,E=p
 jobs=[]
 for group,es in parts(n,E):
  cand,ids,sign=local(n,group,es,tag,col,G,T)
  if not len(cand):return []
  jobs.append((cand,ids,[i+n for i in sign]))
 jobs.sort(key=lambda x:(len(x[0]),-len(x[1])))
 q=np.full(n+tag.max()+1,-1,'i2');out=[];used=np.zeros(len(G),bool)
 calls=0
 def join(i):
  nonlocal calls
  if len(out)>1:return
  calls+=1
  if calls>20000:raise Unfinished
  if i==len(jobs):
   ans=q[:n].copy()
   if len(out)==0 or not np.array_equal(out[0],ans):out.append(ans)
   return
  choice,ids,sig=jobs[i]
  pin=[a for a in sig if q[a]>=0]
  fresh=[a for a in sig if q[a]<0]
  ok=~used[choice[:,ids]].any(1)
  if pin:ok&=(choice[:,pin]==q[pin]).all(1)
  index=ids+fresh
  for v in choice[ok]:
   if len(out)>1:return
   q[index]=v[index];used[v[ids]]=True
   join(i+1)
   used[v[ids]]=False;q[index]=-1
 join(0)
 for y in out:
  a,b,c=np.array(r,dtype=int).reshape(-1,3).T
  assert len(np.unique(y))==n and (T[G[y[a]],y[b]]==y[c]).all()
 return out
def solve(n,triples,G,T):
 try:u=solve_inner(n,triples,G,T)
 except Unfinished:return -1,[]
 return len(u),u
def unit_test():
 r=np.random.default_rng(849562)
 total=np.zeros(3,int);n=5;W=8
 candidates=np.array(list(itertools.permutations(range(W),n)))
 for j in range(500):
  g=r.integers(2,size=W)
  u=np.empty((2,W),int)
  while True:
   for a in range(2):u[a]=np.r_[r.permutation(n),r.permutation(W-n)+n]
   if not (u[0]==u[1]).any():break
  order=r.permutation(W);T=order[u[:,np.argsort(order)]];G=g[np.argsort(order)]
  a,b=r.integers(0,n,size=(2,r.integers(1,n*n)))
  c=u[g[a],b]
  if j%3==1:c[r.integers(len(c))]=r.integers(n)
  ans=candidates[(T[G[candidates[:,a]],candidates[:,b]]==candidates[:,c]).all(1)]
  k,z=solve(n,list(zip(a,b,c)),G,T)
  assert k==min(len(ans),2)and(k!=1 or np.array_equal(ans[0],z[0])),(j,k,len(ans))
  total[k]+=1
 print('small checks',total.tolist(),flush=True)
if __name__=='__main__':unit_test()
