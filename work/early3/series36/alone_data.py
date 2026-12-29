# Simulation and hidden judging records. Never imported by the compiler or interpreter.
import itertools
import numpy as np
from anondata import seeds
def setup():
 rr=np.random.default_rng(7927143)
 options=np.array([p for p in itertools.permutations(range(8))if all(j!=a for j,a in enumerate(p))])
 earlier=set(map(tuple,np.load('raw/teach_6101.npz')['rules'][::8]))|set(map(tuple,np.load('raw/caldrift_6101.npz')['program'][::8]))
 order=rr.permutation(len(options))
 truth=np.stack([p for p in options[order] if tuple(p) not in earlier][:256])
 wrong=truth.copy()
 for p in wrong:
  i,j=rr.choice(8,2,False)
  p[i],p[j]=p[j],p[i]
 assert np.all((truth==wrong).sum(1)==6)
 for s in seeds:
  r=np.random.default_rng(5724911+s)
  v=np.load(f'data/vault_{s}.npz')
  keys=np.load(f'data/judge_stories_{s}.npz')['vocabulary']
  idx=np.argsort(keys);names=keys[idx]
  vectors=v['movement'][idx]
  def utter(q,terms):
   return np.array([[f'若{terms[i]}则{terms[j]}'for i,j in enumerate(row)]for row in q])
  def obs(n,k,rule):
   pos=r.uniform(-40,40,(n,2))
   bound=np.stack([pos-vectors[k],pos],1) if rule is None else np.stack([pos-vectors[k],pos,pos+vectors[rule]],1)
   return (bound@v['axes']+v['shift']+r.normal(0,.011,(*bound.shape[:2],12))).astype('f')
  which=r.integers(8,size=(len(truth),64));future=np.take_along_axis(truth,which,1)
  evidence=obs(which.size,which.flatten(),future.flatten()).reshape(len(truth),64,3,12)
  starts=r.random((len(truth),8)).argsort(1)
  initial=obs(starts.size,starts.flatten(),None)
  letters=r.permutation(list('甲乙丙丁戊己庚辛'))
  np.savez_compressed(f'data/closed_input_{s}.npz',initial=initial)
  for label,alphabet,code in [('wrong',names,wrong),('correct',names,truth),('sameSymbols',letters,truth)]:np.savez_compressed(f'data/instructions_{s}_{label}.npz',names=alphabet,rules=utter(code,alphabet))
  np.savez_compressed(f'data/closed_text_{s}.npz',names=names,correct=utter(truth,names),wrong=utter(wrong,names),sameSymbols=utter(truth,letters),alphabet=letters)
  np.savez_compressed(f'data/closed_feedback_{s}.npz',observations=evidence)
  np.savez_compressed(f'data/closed_vault_{s}.npz',mapping=truth,corrupt=wrong,which=which,starts=starts,vectors=vectors@v['axes'],excluded=len(earlier))
if __name__=='__main__':setup()


