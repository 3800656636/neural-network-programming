from subset import *
import classic52 as old
import torch
torch.set_num_threads(1)
def main(dev='cuda'):
 fs=[np.load(f'raw/subset_{i}.npz')for i in range(12)]
 for j,spec in enumerate(fs[0]['specs']):
  dest=Path(f'raw/strong_{j}.npz')
  if dest.exists():continue
  A,B=[torch.tensor(np.stack([f[f'{j}_{k}']for f in fs]),device=dev,dtype=torch.float32)for k in ['a','b']]
  ans={}
  start=time.perf_counter()
  for mode in ('dist','corr'):
   torch.manual_seed(8493+j)
   tmp=[]
   for i in range(0,len(A),4):
    tmp.append(old.solve(A[i:i+4],B[i:i+4],mode))
   for k in ('local','beam','refine'):
    ans[mode+'_'+k]=np.concatenate([r[k].cpu().numpy()for r in tmp])
  np.savez(dest,**ans)
  print(j,*spec,round(time.perf_counter()-start,2),flush=True)
def rigid(a,b,fallback):
 # Search translated pairs of log-distance profiles. A 3rd vertex with the same log-ratio joins its edge. Accept only a large exact clique.
 n,m=len(a),len(b);edge=np.triu_indices(n,1)
 k=np.argsort(a[edge])[:10];ii,jj=(t[k] for t in edge)
 da=np.log(a+np.eye(n));db=np.log(b+np.eye(m))
 # Filter candidate edges using recurrence of their ratios across other independent edges.
 u,v=np.triu_indices(m,1);q=np.sort(db[u,v]);dif=da[edge].reshape(-1)
 tol=2.e-5
 for i,j in zip(ii,jj):
  shift=db[u,v]-da[i,j]
  ix=np.arange(len(shift))
  # All true ratios land at virtually identical shift. Short edges have fewer accidental agreements.
  hits=0
  for t in np.sort(dif)[:min(len(dif),36)]:
   x=shift[ix]+t;r=q.searchsorted(x)
   err=np.minimum(abs(q[r.clip(0,len(q)-1)]-x),abs(q[(r-1).clip(0,len(q)-1)]-x))
   hits=hits+(err<tol)
  z=hits.argsort()[::-1][:3]
  if hits[z[0]]<min(8,n//2):continue
  for e in z:
   for h,l in ((u[e],v[e]),(v[e],u[e])):
    d0=shift[e];p=np.full(n,-1,dtype=int);p[i]=h;p[j]=l
    for row in np.argsort(da[i]+da[j]):
     if row in (i,j):continue
     mask=p>=0
     ww=np.max(abs(db[p[mask]]-d0-da[mask,row,None]),axis=0)
     ww[p[mask]]=np.inf
     if ww.min()<tol:p[row]=ww.argmin()
    have=p>=0
    if have.sum()<max(6,n*.6):continue
    if not have.all():
     bad=~have;ids=np.setdiff1d(np.arange(m),p[have])
     dist=cdist(da[bad][:,have]+d0,db[ids][:,p[have]])
     p[bad]=ids[pick(dist)]
    return p
 return fallback
if __name__=='__main__':main()


