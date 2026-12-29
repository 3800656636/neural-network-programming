# Simulator only. The program translator, frozen model and tests do not import this file.
from stats36 import *
def create(prefix='private',seed=73618231):
 r=np.random.default_rng(seed)
 prev=set(tuple(k)for k in np.load('data/closed_vault_6101.npz')['mapping'])
 prev|=set(tuple(k)for k in np.load('raw/teach_6101.npz')['rules'])
 prev|=set(tuple(k)for k in np.load('raw/caldrift_6101.npz')['program'])
 if prefix!='private':prev|=set(map(tuple,np.load('data/private_vault_6101.npz')['law'].reshape(-1,8)))
 P=np.stack([a for a in itertools.permutations(range(8))if a not in prev])
 n=256;G=np.array([r.permutation(8)<4 for _ in range(n)])
 U=P[r.choice(len(P),n,False)];W=[]
 seen=set(map(tuple,U))
 for u in U:
  while True:
   v=r.permutation(8)
   if tuple(v) not in prev|seen and np.all(u!=v):break
  seen.add(tuple(v));W.append(v)
 law=np.stack([U,W],axis=1)
 wrong=law.copy()
 for v in wrong.reshape(-1,8):
  i,j=r.choice(8,2,False);v[i],v[j]=v[j],v[i]
 assert np.all((law!=wrong).sum(-1)==2)
 for s in range(6101,6109):
  vault=np.load(f'data/vault_{s}.npz')
  words=np.load(f'data/judge_stories_{s}.npz')['vocabulary'];order=words.argsort();names=words[order]
  vec=vault['movement'][order]@vault['axes']
  rng=np.random.default_rng(s+14362900+(seed-73618231))
  def tables(table):
   return np.stack([np.stack([['若'+names[i]+'则'+names[t[i]] for i in range(8)]for t in pair]) for pair in table])
  np.savez_compressed(f'data/{prefix}_text_{s}.npz',correct=tables(law),wrong=tables(wrong),groups=np.stack([names[g]for g in G]))
  def location(n):
   return rng.uniform(-40,40,(n,2))@vault['axes']+vault['shift']+rng.normal(0,.011,(n,12))
  def history(p,k):
   return np.stack([p-vec[k]+rng.normal(0,.016,p.shape),p],1)
  site=np.stack([location(n),location(n)],1)
  z=np.arange(n*64);prg=z//64;a=z//8%8;b=z%8
  A=history(site[:,0].repeat(8,axis=0),np.tile(np.arange(8),n))
  B=history(site[:,1].repeat(8,axis=0),np.tile(np.arange(8),n))
  snap=np.stack([A[prg*8+a],B[prg*8+b]],1).astype('f')
  branch=G[prg,a].astype(int);answer=law[prg,branch,b]
  # Shuffled test; no public row order or answer in the deployment files.
  idx=rng.permutation(len(a))
  np.savez_compressed(f'data/{prefix}_camera_{s}.npz',clip=snap[idx])
  np.savez_compressed(f'data/{prefix}_access_{s}.npz',programID=prg[idx])
  def feedback():
   trials=128;task=np.repeat(np.arange(n),trials)
   ia=rng.integers(8,size=len(task));ib=rng.integers(8,size=len(task))
   pa=location(len(task));pb=location(len(task))
   state=np.stack([history(pa,ia),history(pb,ib)],1)
   ans=law[task,G[task,ia].astype(int),ib]
   y=pa+vec[ans]+rng.normal(0,.016,(len(pa),12))
   np.savez_compressed(f'data/{prefix}_train_{s}.npz',camera=state.astype('f'),future=y.astype('f'))
  feedback()
  np.savez_compressed(f'data/{prefix}_vault_{s}.npz',law=law,wrong=wrong,guard=G,keyA=a[idx],keyB=b[idx],branch=branch[idx],answer=answer[idx],vectors=vec,restore=np.argsort(idx))
  print(s,len(answer),flush=True)
if __name__=='__main__':create()
