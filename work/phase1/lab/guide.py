"""Position refinement learned from a later contact pose in a demonstration, with no object annotations.
All keys are frozen, neutral-action NSM native proposals. Domain means use different unpaired resets.
"""
from models import *
from body import seq, event
def inputs(z):
 a=z.new_zeros((len(z),3,4,7));a[:,:2,:,6]=-1
 return z,a
def proposals(m,z):
 # Use native content across time. Remove no visual features by hand.
 return m(*inputs(z))[1].mean(1)
def embed(net,pca,frames):
 from encode import batch
 from prepare import project
 f=frames.reshape(-1,2,*frames.shape[-3:])
 z=torch.cat([project(batch(net,f[i:i+12]).half().float(),pca).half().float()for i in range(0,len(f),12)])
 return z.reshape(-1,3,144,128)
@torch.inference_mode()
def views(names):
 from encode import encoder
 net=encoder();pca=torch.load('weights/project.pt',map_location='cuda',weights_only=True)
 for n in names:
  f=np.load(L/'source'/(n+'.npz'))
  z=embed(net,pca,f['images'])
  np.save(M/f'{n}_z.npy',z.half().cpu().numpy())
  print(n,z.shape,flush=True)
def source(key):
 meta=read(M/f'templates_{key}.json')
 pol=next(r for r in meta if r['toggle'])
 ids=pol['ids']
 z=tensors(np.stack([seq(i)['x'][:3]for i in ids]))
 # Differences from the median hand position at the end of the first grip transition.
 t=tensors(np.stack([.5*(event(i)['p']+event(i)['p0']) for i in ids]))[:,:2]
 return z,t-t.median(0).values,ids
def fit_guide(P,T,ridge=.15,power=1.5):
 base=P.mean(0);X=P-base
 # Self-select sites via leave-one-out prediction of later effector positions.
 G=torch.einsum('nsc,msc->snm',X,X);diag=G.diagonal(dim1=1,dim2=2).mean(1).clamp_min(1.e-8)
 G=G/diag[:,None,None]
 eye=torch.eye(len(X),device=P.device)
 inv=torch.linalg.inv(G+.45*eye+1.)
 err=(inv@T)/inv.diagonal(dim1=1,dim2=2).unsqueeze(-1)
 skill=(1.-err.square().mean(1)/T.square().mean(0)).clamp_min(0.)
 # Robust mixture of high reliability sites. If no position is informative, use a global mean.
 w=skill.pow(power)
 w=w/w.sum(0).clamp_min(1.e-8)
 A=torch.einsum('sij,sd->dij',G,w)
 inv=torch.linalg.inv(A+ridge*eye+1.)
 coeff=torch.einsum('dij,jd->id',inv,T)
 return dict(base=base,X=X,W=w/diag[:,None],coeff=coeff,skill=skill,w=w)
def apply(P,g):
 gram=torch.einsum('nsc,msc->snm',P-g['base'],g['X'])
 return torch.einsum('snm,sd,md->nd',gram,g['W'],g['coeff'])+g['coeff'].sum(0)
def camera(m,name):return proposals(m,tensors(np.load(M/(name+'_z.npy'))))
@torch.inference_mode()
def fit(key):
 m=model(key);z,t,ids=source(key)
 P=proposals(m,z)
 out=fit_guide(P,t)
 # Report nested leave-one-out error for the position regression (all targets robot proprioception).
 preds=torch.stack([apply(P[i:i+1],fit_guide(P[torch.arange(len(P))!=i],t[torch.arange(len(t))!=i]))[0]for i in range(len(P))])
 print(key,'mm errors mean/loo',t.abs().mean(0)*1000,(preds-t).abs().mean(0)*1000,'max skill',out['skill'].max(0))
 styles=torch.stack([camera(m,f'adapt{i}').mean(0)for i in range(3)])
 out['delta']=styles-styles[:1]
 out['sha']=digest(m)
 torch.save(out,M/f'guide_{key}.pt')
 f=camera(m,'dev_cam')
 a=apply(f,out).reshape(-1,3,2)
 b=apply(f-out['delta'].repeat(10,1,1),out).reshape(-1,3,2)
 print('dev shift mean abs difference mm',((a[:,1:]-b[:,:1]).abs().mean((0,2))*1000).tolist(),((b[:,1:]-b[:,:1]).abs().mean((0,2))*1000).tolist())
 np.savez(R/f'guide_dev_{key}.npz',plain=a.cpu().numpy(),corrected=b.cpu().numpy(),target=t.cpu().numpy(),loo=preds.cpu().numpy())
 print((b[:5,0]*1000).round())
def guide(key,m):
 d=torch.load(M/f'guide_{key}.pt',weights_only=True,map_location='cuda')
 assert d['sha']==digest(m)
 return d
if __name__=='__main__':
 import sys
 if 'cache'not in sys.argv:views(['dev_cam','adapt0','adapt1','adapt2'])
 for key in 'AB':fit(key)
