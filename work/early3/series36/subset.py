# Additional matching controls on the existing 330-word lexical archive. No sensor labels or visual features.
from pathlib import Path
import numpy as np, itertools, json,time
from scipy.optimize import linear_sum_assignment as lsa
from scipy.spatial.distance import cdist,pdist,squareform
from scipy.linalg import eigh
def unit(a):return a/np.linalg.norm(a,axis=1,keepdims=True).clip(1e-10)
def distances(x):
 g=squareform(pdist(x))
 return g/g[np.triu_indices(len(g),1)].mean()
def pick(C):
 i,p=lsa(C);return p
def signature(d,k=32):
 i=np.triu_indices(len(d),1)
 x=np.sort(d,axis=1)[:,1:]
 return x[:,np.linspace(0,x.shape[1]-1,k).round().astype(int)]
def graph_moments(a):
 x=a**2;z=.5*(x.mean(0,keepdims=True)+x.mean(1,keepdims=True)-x-x.mean())
 w,q=eigh(z,subset_by_index=[len(z)-6,len(z)-1])
 return abs(q)*np.sqrt(len(z))
def phi(a,b,p):
 i,j=np.triu_indices(len(p),1)
 d=b[p[i],p[j]].clip(1e-12);z=a[i,j]
 return np.square(d*(d@z)/(d@d)-z).mean()
def gw(a,b,partial,warm,it=22):
 # Normalized total source mass n. Balanced target capacity n/m, or capacity 1 for a partial injection into a larger graph.
 n,m=len(a),len(b);r=np.arange(n)
 mult=m//n
 assert mult*n==m
 u=np.full((n,m),1/m)
 u[r,warm]+=1.
 if partial:u*=.5
 else:u/=2
 def objective(P):
  x=P.sum(1);y=P.sum(0)
  return x@(a*a)@x+y@(b*b)@y-2*np.sum((a@P@b.T)*P)
 if not partial:u[:]=1/m
 # Frank-Wolfe, exact quadratic line search, exact linear assignment subproblem.
 for _ in range(it):
  grad=-2*a@u@b.T
  if partial:grad+=((b*b)@u.sum(0))[None,:]
  v=np.zeros_like(u)
  if partial:v[r,pick(grad)]=1
  else:
   p=pick(np.repeat(grad,mult,axis=0))
   v[np.arange(m)//mult,p]=1/mult
  f0=objective(u);f1=objective(v);fh=objective((u+v)/2)
  q=2*(f1+f0-2*fh);w=f1-f0-q
  alpha=np.clip(-w/(2*q),0,1) if q>1e-10 else float(f1<f0)
  if alpha<1e-7:break
  u=u*(1-alpha)+v*alpha
 return pick(-u)
def pca_basis(D,d):
 z=-.5*D**2;z=z-z.mean(1,keepdims=True)-z.mean(0,keepdims=True)+z.mean()
 w,q=eigh(z,subset_by_index=[len(z)-d,len(z)-1])
 return q*np.sqrt(w.clip(0))
def wp(a,b,initial):
 d=min(16,len(a)-1)
 x=pca_basis(a,d);y=pca_basis(b,d);p=initial.copy()
 best=phi(a,b,p);ans=p
 for i in range(25):
  t=y[p].mean(0)
  U,S,Vt=np.linalg.svd(x.T@(y[p]-t),full_matrices=False)
  f=x@(U@Vt)*(S.sum()/np.square(x).sum())+t
  k=pick(cdist(f,y))
  if (k==p).all():break
  p=k;err=phi(a,b,p)
  if err<best:best=err;ans=k
 return ans
def ordering(d):
 # Start at a rare short edge. Subsequent globally distinctive incident edges are visited first.
 v=((d-1)**2);np.fill_diagonal(v,0)
 a,b=np.unravel_index(np.argmax(v),v.shape)
 p=[a,b]
 while len(p)<len(d):
  h=v[p].sum(0);h[p]=-1;p.append(int(h.argmax()))
 return np.array(p)
def top(x,k):
 flat=x.flatten()
 return np.argpartition(flat,k-1)[:k]
def triangle(A,B,order,width):
 # Enumerate candidate triangles in blocks, scoring the variance of logarithmic length ratios.
 ai,aj,ak=order[:3];m=len(B)
 i,j=np.where(~np.eye(m,dtype=bool));n=len(i)
 best=[]
 for l in range(0,n,256):
  ii,jj=i[l:l+256],j[l:l+256]
  u=(A[ai,aj]-B[ii,jj])[:,None]
  a=A[ai,ak]-B[ii];b=A[aj,ak]-B[jj]
  y=u+a+b;v=u*u+a*a+b*b
  cost=v-y*y/3
  row=np.arange(len(ii));cost[row,ii]=np.inf;cost[row,jj]=np.inf
  q=top(cost,min(width,cost.size))
  part=q//m;k=q%m
  best.append(np.column_stack([cost[part,k],ii[part],jj[part],k,y[part,k],v[part,k]]))
 w=np.concatenate(best)
 w=w[np.argsort(w[:,0])[:width]]
 return w[:,1:4].astype(int),w[:,4],w[:,5]
def beam(a,b,width=128,ratio=True):
 order=ordering(a);n=len(a);m=len(b)
 if ratio:
  A=np.log(a+np.eye(n));B=np.log(b+np.eye(m))
  path,u,v=triangle(A,B,order,width);start=3
 else:
  A=a;B=b
  path=np.arange(m)[:,None];u=np.zeros(m);v=u.copy();start=1
 for i in range(start,n):
  rel=A[order[i],order[:i]]
  # Per-extension sufficient statistics, indexed by possible word at current step.
  b0=B[path].reshape(len(path),i,m)
  ss=v[:,None]+np.sum(rel*rel)+np.sum(b0*b0,axis=1)-2*np.einsum('bim,i->bm',b0,rel)
  zz=u[:,None]+rel.sum()-b0.sum(1)
  score=ss-zz*zz/((i+1)*i/2) if ratio else ss.copy()
  score[np.arange(len(path))[:,None],path]=np.inf
  q=top(score,min(score.size,width));q=q[np.argsort(score.ravel()[q])]
  x,y=q//m,q%m
  path=np.column_stack([path[x],y])
  u=zz[x,y];v=ss[x,y]
 return path[0,np.argsort(order)]
def solve(a,b,width=128):
 p=pick(cdist(signature(a),signature(b)))
 out={'distance':p,'spectral':pick(cdist(graph_moments(a),graph_moments(b)))}
 out['GW']=gw(a,b,False,p);out['partialGW']=gw(a,b,True,p)
 out['WP']=wp(a,b,p)
 out['beam']=beam(a,b,width,False)
 out['scaleTriangle']=beam(a,b,width,True)
 return out
def database():
 z=Path('data/subset.npz')
 if not z.exists():
  d=np.load('../../e52/data.npz');np.savez_compressed(z,**{k:d[k]for k in ['w','x','ctx','qwen']})
 return np.load(z)
def make(d,r,n,m,kind):
 x=unit(d['x'].astype(float))
 base=r.permutation(len(x))[:m];target=r.permutation(m)[:n]
 y=x[base[target]]
 rot=np.linalg.qr(r.normal(size=(x.shape[1],x.shape[1])))[0]
 sigma=np.mean(np.linalg.norm(x-x.mean(0),axis=1))
 if kind in ('weak','medium','strong'):
  eta={'weak':.05,'medium':.35,'strong':.70}[kind]
  y=unit(y+eta*r.normal(size=y.shape)*sigma/np.sqrt(y.shape[1]))
 if kind=='prompt':y=unit(d['ctx'][base[target]].astype(float))
 if kind=='cross':y=unit(d['qwen'][base[target]].astype(float));rot=np.eye(y.shape[1])
 if kind=='polysemy':
  selected=r.choice(n,n//5,False)
  y[selected]=unit(y[selected]+y[np.roll(selected,1)])
 if kind=='missing':
  # Replace 20% of queries by removed words. Candidate list here has 300 elements.
  bad=r.choice(n,n//5,False)
  u=np.setdiff1d(np.arange(len(x)),base)
  y[bad]=x[r.choice(u,len(bad),False)];target[bad]=-1
 y=y@rot*r.uniform(.3,4)+r.normal(size=y.shape[1])
 return distances(y),distances(x[base]),target,base
def run():
 d=database()
 specs=[(30,330,k)for k in ['same','weak','medium','strong','prompt','cross','polysemy']]+[(30,300,'missing')]+[(n,m,'medium')for n,m in [(10,110),(20,220),(30,30),(30,60),(30,120)]]
 for rep in range(12):
  out=Path(f'raw/subset_{rep}.npz')
  if out.exists():continue
  bank={};start=time.perf_counter()
  for j,(n,m,k) in enumerate(specs):
   # Paired subsets for all perturbations at a fixed n and m.
   a,b,target,base=make(d,np.random.default_rng(982371+rep*1000+m),n,m,k)
   p=solve(a,b)
   bank.update({f'{j}_{key}':v for key,v in p.items()})
   bank[f'{j}_truth']=target;bank[f'{j}_base']=base
   bank[f'{j}_a']=a;bank[f'{j}_b']=b
   print(rep,n,m,k,*[round(np.mean(v==target),3)for v in p.values()],round(time.perf_counter()-start,1),flush=True)
  np.savez_compressed(out,specs=np.array(specs),methods=list(p),**bank)
if __name__=='__main__':run()
