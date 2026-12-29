"""Recover the role of speech propositions from behavioral responses without seeing speaker or digit annotations."""
from frozen_numpy import *
from stats36 import *
from voice_interact import response
from thirty_closed import closed
from thirty_feedback import separate
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.cluster.vq import kmeans2
def same(x):
 # Repeated response propositions induce connected components among source propositions.
 n,m=x.shape[:2];d={};edges=[]
 for i,row in enumerate(x):
  for v in row:
   a=d.setdefault(v.tobytes(),i);edges.append((a,i))
 a,b=np.array(edges).T
 C=coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n))
 return connected_components(C,directed=False)[1]
def km(x,seed):
 x=unit(x-x.mean(0))
 score=1e9
 for j in range(6):
  c,ids=kmeans2(x,10,iter=25,minit='++',seed=seed+j)
  loss=np.square(x-c[ids]).mean()
  if loss<score:best=ids;score=loss
 return best
def pair(terms,A,follow,G,T):
 # The response bank consists solely of already seen histories available in non-linguistic form.
 idx={v.tobytes():j for j,v in enumerate(A)}
 if len(np.unique(terms))!=10:return -3,np.full(len(A),-1),[]
 samples=[]
 for i in range(10):
  group=np.where(terms==i)[0]
  x=A[group].reshape(len(group),-1)
  samples.append(group[((x-x.mean(0))**2).sum(1).argmin()])
 active=np.zeros((10,10),bool)
 trace=[]
 def ask(a,b):
  y=follow(samples[a],samples[b],A)
  value=terms[idx[y.tobytes()]]
  trace.append((a,b,value));active[a,b]=True
 for j in range(10):ask(j,j)
 while True:
  u,chosen=closed(10,trace,G,T)
  if u==1:return 1,chosen[0][terms],trace
  if u!=2:return u,np.full(len(A),-1),trace
  q=separate(G,T,*chosen,active)
  if q is None:return 2,np.full(len(A),-1),trace
  ask(*q)
def run(i):
 data=dense(f'raw/voiceNative_{i}.npz')
 A=data['A'];R=data['R'];U=data['A_start'];V=data['R_start']
 d=dense('data/voicePrograms.npz')
 G,T=d['trigger'],d['operator']
 terms={};results={};traces={};summ=[]
 for j in range(8):
  ask,follow=response(i,j)
  P=ask(R)
  V0=ask(V)
  methods={f'exact{n}':same(P[:,:n])for n in [1,2,4,8]}
  if j==0:
   methods['direct']=km(A.reshape(len(A),-1),48115+i)
   for n in (4,8,16):
    methods['mean'+str(n)]=km(P[:,:n].mean(1).reshape(len(A),-1),4377+n+i)
   methods['random8']=same(V0[:,:8])
   methods['shuffled']=same(np.random.default_rng(452882+i).permutation(P[:,:8].reshape(-1,3,48),axis=0).reshape(len(A),8,3,48))
  for name,x in methods.items():
   key=name+'_'+str(j)
   c,code,proof=pair(x,U if name=='random8'else A,follow,G,T)
   terms[key]=x;results[key]=code;traces[key]=np.array(proof,dtype=int).reshape(-1,3)
   summ.append(dict(fold=i,rep=j,name=name,groups=len(np.unique(x)),aligned=int(c==1),status=c,extra=len(proof)))
 np.savez_compressed(f'raw/voiceTerms_{i}.npz',**terms)
 np.savez_compressed(f'raw/voicePseudo_{i}.npz',**results)
 np.savez_compressed(f'raw/voiceEvidence_{i}.npz',**traces)
 print(i,[(k['name'],k['groups'],k['status'],k['extra'])for k in summ if k['rep']==0],flush=True)
 return summ
if __name__=='__main__':write('summary/V_probes.csv',sum([run(i)for i in range(6)],[]))
