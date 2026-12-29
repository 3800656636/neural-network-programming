# Calibrate using only traces from unlabelled observations. No judge paths.
from stats36 import *
root=Path('semredo')
def readpart(key,k0=0,k1=24):
 return np.concatenate([np.load(root/'trace'/f'p{k}.npz')[key] for k in range(k0,k1,8)])
def main():
 words=np.load(root/'audit.npz')['words'][:3];log=[]
 obs=readpart('cost').mean(2).reshape(8,3,2,7).transpose(0,2,1,3).astype('d')
 # Equal priors; a single per-scene predictive error. Each branch can keep the original state.
 prior=np.zeros((2,3,3))
 for i,o in enumerate(obs):
  prior-=(o[:,:,1:4]-o[:,:,:1])
  q=np.exp((prior-prior.max(-1,keepdims=True))/obs[:i+1,:,:,:1].mean(0).clip(1e-8));q/=q.sum(-1,keepdims=True)
  for a,j in np.ndindex(2,3):
   log.append(dict(round=i+1,table=a,domain=j,**dict(zip(words,q[a,j])),proposal=words[q[a,j].argmax()]))
 write(root/'feedback.csv',log)
 costs=obs.mean(0)
 ids=costs[:,:,1:4].argmin(-1)+1
 reject=(costs[:,:,0]<=costs[:,:,1:4].min(-1))
 assert np.array_equal(q.argmax(-1)+1,ids)
 auto=np.where(reject,0,ids)
 # Re-read blind command effects with the earlier Transformer, discarding any assumed one-to-one constraint.
 after=readpart('readback')[...,:3];before=readpart('before')[...,:3]
 change=(after-before[:,:,:,None]).mean((0,2))
 perm=list(itertools.permutations(range(3)))
 readmap=np.array([perm[np.argmax([s[p,np.arange(3)].sum()for p in perm])]for s in change])+1
 print('unconstrained command per word',change.argmax(1)+1,'bijection',readmap,'feedback',auto,flush=True)
 # Lock decisions for every counterfactual text, not just winning ones.
 x=readpart('cost',24,216)
 act=x.argmin(-2)
 assert act.shape==(192,2,3,7)
 np.savez(root/'sealed.npz',predcost=x,actions=act,auto=auto,prior=q,mean=costs,change=change,readmap=readmap,words=words)
if __name__=='__main__':main()

