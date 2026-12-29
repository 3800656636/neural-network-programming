"""Anonymous program relations. No access to words, oracle labels, test inputs, or program-specific target IDs."""
from stats36 import *
from frozen_numpy import *
from collections import deque
where=Path('data/words30')
def anonymous(s):
 d=dense(f'models/letters_{s}.npz')
 mem=dense(f'models/terms_{s}.npz')
 obs=dense(where/f'trials_{s}.npz')
 p=sensor(obs['clips'].reshape(-1,2,12),d).reshape(-1,72)
 ids=(unit(p)@mem['key'].T).argmax(1).reshape(obs['clips'].shape[:3])
 step=execute(mem['write'],d)
 # Anonymous outcomes, based solely on the actual model response to each complete, three-round write.
 def response(y):
  z=y-obs['clips'][:,0,:,None,1]
  q=2*z@step.T-(step**2).sum(1)
  return q.argmax(-1)
 y=np.stack([response(a)for a in [obs['future'],*obs['corrupt']]])
 return ids,y,len(step)
def orient(N,rows):
 # Two incoming probes at the same B determine whether the A words belong to the same side.
 parent={};adj=[[]for _ in range(N)]
 for a,b,c in rows:
  j,v=parent.setdefault(b,(a,c))
  side=int(c!=v);adj[j].append((a,side));adj[a].append((j,side))
 labels=[-1]*N;labels[0]=0;front=deque([0])
 while front:
  x=front.popleft()
  for y,k in adj[x]:
   v=labels[x]^k
   if labels[y]<0:labels[y]=v;front.append(y)
   elif labels[y]!=v:return None,'conflict'
 if -1 in labels:return None,'partialGuard'
 return np.array(labels),'ok'
def identify(n,triples,G,T):
 tag,status=orient(n,triples)
 if tag is None:return status,0,None
 q=len(G);adj=[[]for _ in range(n)];seen={};inv=np.argsort(T,axis=1)
 for a,b,c in triples:
  u=tag[a]
  if (b,u) in seen:
   if seen[b,u]!=c:return 'conflict',0,None
  else:
   adj[b].append((c,u,True));adj[c].append((b,u,False));seen[b,u]=c
 # Every solution is pinned by the image of node zero and one global flip.
 x=np.full((n,2*q),-1,dtype=np.int16);x[0]=np.tile(np.arange(q),2)
 flip=np.repeat([0,1],q)
 ok=(G[x[0]]==flip)
 front=deque([0])
 while front:
  a=front.popleft()
  for b,side,direct in adj[a]:
   y=(T if direct else inv)[side^flip,x[a]]
   if x[b,0]<0:
    x[b]=y;front.append(b)
    ok&=(G[x[b]]==(tag[b]^flip))
   else:ok&=x[b]==y
   if not ok.any():return 'incompatible',0,None
 if (x<0).any():return 'partialActions',0,None
 C=x[:,ok].T
 C=C[(np.diff(np.sort(C,axis=1),axis=1)>0).all(1)]
 if not len(C):return 'incompatible',0,None
 # Full independent check against all acquired observations, including the guard.
 a,b,c=np.asarray(triples).T
 assert (T[G[C[:,a]],C[:,b]]==C[:,c]).all()
 return ('unique' if len(C)==1 else 'multiple'),len(C),C
def query(n,read,kind,random):
 log=[]
 def get(a,b):
  y=read(a,b);log.append((a,b,y));return y
 if kind.startswith('random'):
  for a in random[:int(kind[6:])]:get(a//n,a%n)
  return log
 probes=[get(i,0)for i in range(n)]
 a,b=0,next((j for j in range(n)if probes[j]!=probes[0]),-1)
 if b<0:return log
 for j in range(1,n):get(a,j)
 if kind!='one':
  for j in range(1,n):get(b,j)
 return log
def vote(Y,r):
 if r==1:return Y[1]
 return np.eye(Y.shape[-1],dtype='i1')[Y[1:1+r]].sum(0).argmax(2)
def calibration(s):
 lang=np.load(where/f'language_{s}.npz')
 G,T,G2,T2=[lang[k]for k in ['guard','rule','doubleG','doubleT']]
 ids,y,n=anonymous(s)
 rng=np.random.default_rng(5182931+s)
 methods=['active','one','random88','random120','random180','random900','swapped','double','shuffle','noise1','noise3','noise5']
 results=[];maps=[];proof=[]
 for j,(a,b) in enumerate(ids):
  ok=bool(len(np.unique(a))==len(np.unique(b))==n)
  order=rng.permutation(n*n)
  for kind in methods:
   if not ok:status,count,C,log='missingInput',0,None,[]
   else:
    f=y[:,j][:,a.argsort()][:,:,b.argsort()]
    selected=f[0]
    if kind=='shuffle':selected=rng.permutation(selected.ravel()).reshape(n,n)
    if kind.startswith('noise'):selected=vote(f,int(kind[5:]))
    args=(G2[j],T2[j]) if kind=='double'else (G[(j+1)%64],T[(j+1)%64])if kind=='swapped'else (G[j],T[j])
    log=query(n,lambda a,b:selected[a,b],kind,order)
    status,count,C=identify(n,log,*args)
   scale=int(kind[-1])if kind.startswith('noise')else 1
   results.append(dict(seed=s,panel=j,mode=kind,queries=scale*len(log),unique=int(status=='unique'),status=status,solutions=count))
   maps.append(C[0]if count==1 else np.full(n,-1))
   traces=np.full((900,3),-1,'i2');traces[:len(log)]=np.array(log).reshape(-1,3)
   proof.append(traces)
 out={k:np.array([r[k]for r in results])for k in results[0]}
 np.savez_compressed(f'raw/resolve30_{s}.npz',code=maps,chosen=proof,**out)
 print(s,{name:sum(r['unique']for r in results if r['mode']==name)for name in methods},flush=True)
if __name__=='__main__':
 for s in ([int(v)for v in sys.argv[1:]]or list(range(6201,6209))):calibration(s)
