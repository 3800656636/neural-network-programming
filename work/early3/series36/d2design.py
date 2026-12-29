from d2phys import *
import core
def fresh(name,n,seed):
 core.dev='cpu'
 g=cg(seed);p=torch.rand(n,4,generator=g)*1.6-.8
 a=torch.rand(n,2,1,generator=g)*(2*math.pi)
 v=(torch.cat([a.cos(),a.sin()],2)*(.4+.6*torch.rand(n,2,1,generator=g))).flatten(1)
 d={'p':p,'v':v}
 for s in S:
  b=core.Visual()
  b.load_state_dict(torch.load(f'nets/cam_{s}.pt',map_location='cpu',weights_only=True));b.requires_grad_(False).eval()
  d[str(s)]=b(core.images(p,v))
 atomicnp('data/'+name+'.npz',**d)
def covariance(m,h):
 # Mean squared predicted velocity drift across the whole two-body rotation group, linearized at calibration samples.
 I=torch.eye(48,dtype=torch.double)
 A=I+m.M[1].double();B=I+m.M[5].double()
 cov=0
 for a,b in itertools.product(range(4),repeat=2):
  M=torch.linalg.matrix_power(A,a)@torch.linalg.matrix_power(B,b)
  J=m.jac((h.double()@M).float()).reshape(-1,48).double()@M.T
  cov=cov+(J.T@J)/len(h)/16
 return cpu(cov+I*.0001)
def best(A,Q,sets,target):
 # min e^T Q e, subject to A^T e being one-hot. Batched equality constrained solve.
 link=A[sets];X=Q[sets[:,:,None],sets[:,None,:]]
 V=np.linalg.solve(X,link)
 K=link.transpose(0,2,1)@V
 desired=np.eye(8)[:,target,None]
 C=np.linalg.solve(K,desired)
 cost=C[:,target,0]
 best=np.argmin(cost)
 x=np.zeros(48);x[sets[best]]=V[best]@C[best,:,0]
 return cost[best],sets[best],x
def design(m):
 h=testset('trainD',m.seed)[0][:1024]
 Q=covariance(m,h)
 A=cpu(m.B.double())
 paths={};rng=np.random.default_rng(228899)
 for target in range(4):
  active=np.arange(48)
  for k in range(47,7,-1):
   subsets=np.stack([np.delete(active,i) for i in range(len(active))])
   cost,active,x=best(A,Q,subsets,target)
   if k<=18:
    # up to 4 single-coordinate exchanges, scored only on training sensitivity.
    for _ in range(4):
     rest=np.setdiff1d(np.arange(48),active)
     candidates=np.tile(active,(k*len(rest),1))
     candidates[np.arange(len(candidates)),np.repeat(np.arange(k),len(rest))]=np.tile(rest,k)
     val,cand,y=best(A,Q,candidates,target)
     if val>=cost-1.e-12:break
     cost,active,x=val,cand,y
   if k<=20:paths.setdefault(k,[]).append(x)
 return {k:T(np.array(a),torch.float32) for k,a in paths.items()}
@torch.inference_mode()
def run():
 rows=[];trace={}
 for s in S:
  m=Frozen(s);m.seed=s
  maps=design(m)
  atomicnp(f'models/d2support{s}.npz',**{str(k):v for k,v in maps.items()})
 fresh('verifyD',8192,490823)
 for s in S:
  m,x,p,v,z,mask,order,turns=data('verifyD',s)
  B=cfg(m);seq=orderings(m,B)['pivot']
  with np.load(f'models/d2support{s}.npz') as f:maps={int(k):T(f[k]) for k in f.files}
  fixed=[('greedy',k,a) for k,a in maps.items()]+[('QR',k,fitrows(seq,k,B)) for k in [12,13,14,15,16,48]]
  for method,k,D in fixed:
   y=x+(-2*mask.float()*z)@D
   assert int(((x-y)!=0).sum(1).max())<=k
   er=evaluate(m,x,y,z,(p>0)^mask,v,mask,order,turns)
   rows.append(dict(seed=s,method=method,k=k,**report(er)))
   trace[f'{s}_{method}_{k}']=er
 dump('summary/D2_design_seed.csv',rows);atomicnp('raw/D2_design.npz',**trace)
 g=grouped(rows,['method','k'],list(report(er)));dump('summary/D2_design.csv',g)
 for r in g:print(r['method'],r['k'],*[round(r[k],4) for k in ['complete','strict','side','velP95']])
if __name__=='__main__':run()

