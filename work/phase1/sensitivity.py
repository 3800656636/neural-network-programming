"""Input sensitivity of native propositions in every unsupervised node on the single-skill training set.
No annotation or simulator exposure. Perturbations serve as probes and can be out of distribution."""
from tree import *
@torch.inference_mode()
def run():
 m=frozen();D=gettree(m)
 X,A,I=make()
 ops=['translation','grip','history','recent','action_memory']
 agg=torch.zeros(len(ops)+2,K[-1],device='cuda',dtype=torch.double)
 for x,a in zip(X.split(16),A.split(16)):
  x=x[:,:3]
  v=m(x,a)[1];labels=assign(v,D).ravel()
  def add(j,w):agg[j].scatter_add_(0,labels,w.double().ravel())
  add(-1,torch.ones_like(labels));add(-2,v.square().mean(-1))
  for j,op in enumerate(ops):
   z=x.clone();u=a.clone()
   if op=='translation':u[:,-1,:,:3]*=-1
   if op=='grip':u[:,-1,:,6]*=-1
   if op=='history':z[:,:2]=x[:,2:]
   if op=='recent':z[:,2]=x[:,1]
   if op=='action_memory':u[:,:2]=0
   w=m(z,u)[1]
   add(j,(w-v).square().mean(-1))
 a=agg.cpu().numpy()
 def roll(y):return np.concatenate([y.reshape(k,-1).sum(-1)for k in K])
 stats=np.stack([roll(y)for y in a])
 raw=stats[:-2]/stats[-1]
 base=raw[:,:5]@stats[-1,:5]/stats[-1,:5].sum()
 fold=raw/base[:,None]
 print('sensitivity ratios',ops,'first 5',fold[:,:5].T.round(3),flush=True)
 np.savez(root/'sensitivity.npz',names=ops,fold=fold.T,raw=raw.T,paths=paths(),counts=stats[-1])
if __name__=='__main__':run()
