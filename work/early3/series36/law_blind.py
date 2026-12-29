"""Estimate word to motif permutations from sets of unnamed triples and separate program texts."""
from frozen_numpy import *
from stats36 import *
import time
PT=np.array(list(itertools.permutations(range(8))),dtype=np.uint8)
INV=np.argsort(PT,axis=1).astype(np.uint8)
N=len(PT)
ticks=(0,1,2,4,6,8,10,12,16,24,32,48,64)
def anonymous(s):
 d=dense(f'models/dense_{s}.npz')
 a=dense(f'data/private_train_{s}.npz')
 p=np.concatenate([sensor(x,d)for x in np.array_split(a['camera'].reshape(-1,2,12),64)])
 addr=(unit(p.reshape(-1,72))@d['key'].T).argmax(1).reshape(-1,2)
 # Each new observation may be compared with all eight actual machine writes. No names or rule identifiers.
 y=execute(d['write'],d)
 target=a['future']-a['camera'][:,0,1]
 e=((y[:,None]-target[None])**2).sum(2)
 z=e.argmin(0)
 return np.column_stack([addr[:,0]*8+addr[:,1],z]).reshape(256,128,2).astype(np.int16)
def table(g,t):
 # Semantic structure induced by the given instructions in a pure word space, shape [8,8,m].
 return np.stack([r[c]for c,r in zip(g,t)],-1)
def predict(F,ii,x):
 # For candidate ii and input column x, predict output in anonymous coordinates.
 a=INV[ii,x//8];b=INV[ii,x%8]
 return PT[ii[:,None],F[a,b]]
def choices(F,ii,counts,rng):
 # Uniform among surviving bijections; expected number eliminated by revealing each outcome.
 x=np.where(counts>0)[0];m=F.shape[2]
 if len(ii)==1:return rng.choice(x)
 # Determine possible responses to all available unlabeled queries. Bound time by fixed subsample of hypotheses.
 a=ii if len(ii)<=2000 else rng.choice(ii,2000,replace=False)
 a=a[:,None]
 u=F[INV[a,x//8],INV[a,x%8]]
 z=PT[a[:,:,None],u]
 bins=z.astype(np.int32)+np.arange(len(x),dtype=np.int32)[None,:,None]*8
 P=np.bincount(bins.ravel(),minlength=8*len(x)).reshape(len(x),8)
 Q=P
 if m==2:
  tie=(z[:,:,0]==z[:,:,1])
  Q=P-np.bincount(bins[:,:,0][tie],minlength=8*len(x)).reshape(len(x),8)
 return x[np.argmin((P*Q).sum(1)+rng.uniform(0,.01,size=len(x)))]
def solve(obs,F,active,rng):
 # The selector has access only to input frequencies and the observations it has already bought.
 x=obs[:,0];n=np.bincount(x,minlength=64)
 ii=rng.permutation(N)
 pos=0
 marginal=None
 for j in range(65):
  if j in ticks:
   if not len(ii):
    result=np.zeros((8,8),'f');best=np.full(8,-1,dtype=np.int16)
   else:
    best=PT[ii[0]].astype(np.int16)
    if marginal is None:
     k=PT[ii]+np.arange(8,dtype=np.int16)[None,:]*8
     marginal=(np.bincount(k.ravel(),minlength=64)/len(ii)).reshape(8,8).astype('f')
    result=marginal
   yield j,len(ii),best,result
  if j==64 or not len(ii):continue
  if active:
   u=choices(F,ii,n,rng)
   i=np.flatnonzero(x==u)[-n[u]];n[u]-=1
  else:i=j
  a,b=obs[i];keep=(predict(F,ii,a)==b).any(1)
  if not keep.all():ii=ii[keep];marginal=None
def panels(s):
 obs=anonymous(s)
 names,guard,rules=dictionary(dense(f'data/private_text_{s}.npz'))
 for j in range(32):
  for size in [1,2,4,8]:
   rng=np.random.default_rng(s+7362711+size*3129+112819*j)
   idx=np.arange(j*8,j*8+size)
   F=table(guard[idx],rules[idx])
   v=rng.permutation(obs[idx].reshape(-1,2),axis=0)
   yield j,size,'random',v,F
   if size<=2:yield j,size,'active',v,F
   if size==2:
    wrong=(idx+8)%256
    yield j,size,'unrelated',v,table(guard[wrong],rules[wrong])
    u=v.copy();u[:,1]=rng.permutation(v[:,1])
    yield j,size,'scrambled',u,F
    u=v.copy();u[:,1]=v[:,0]%8
    yield j,1,'symmetric',u,np.broadcast_to(np.arange(8,dtype=np.int16)[None,:,None],(8,8,1))
def run():
 for s in range(6101,6109):
  pt=Path(f'raw/lawblind_{s}.npz')
  if pt.is_file():continue
  rows=[];start=time.time()
  for j,k,mode,v,F in panels(s):
   # Same tie-breaking among all variants for the same program group.
   rng=np.random.default_rng(9318714+349211*j+s)
   for n,count,best,prob in solve(v,F,mode=='active',rng):rows.append((j,k,mode,n,count,best,prob))
  np.savez_compressed(pt,**dict(zip(['panel','k','mode','n','surviving','addr','prob'],[np.stack(x)for x in zip(*rows)])))
  print(s,len(rows),round(time.time()-start,3),flush=True)
if __name__=='__main__':run()
