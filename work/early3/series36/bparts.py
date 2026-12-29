from atrain import *
sys.path.insert(0,'local_pkgs')
from sklearn.cluster import KMeans,HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
import warnings
torch.set_num_threads(1)
arch=['full','replace']
def stimulus(s,side,n):
 st=states(n,15940133+s*17+side)
 q=commands(n,17240133+s*17+side,8)
 x,c=encode(*st,q[0])
 return st,q,x,c
def p_set(net,s,side,n):
 st,q,x,c=stimulus(s,side,n)
 return torch.cat([net(a,b,trace=True)[1]for a,b in zip(x.split(256),c.split(256))]).reshape(-1,net.d)
def closest(X,C):
 return (C.square().sum(1)[None,:]-2*X@C.T).argmin(1)
def km(X,k,s):
 x=X.numpy()
 m=KMeans(n_clusters=k,n_init=3,random_state=s,algorithm='lloyd',max_iter=100).fit(x)
 return torch.tensor(m.cluster_centers_)
def hardcoded(C):
 def f(X):return C[closest(X,C)]
 return (f,len(C),C.numel(),1.,dict(C=C))
def nmf(X,k,s):
 # NMF on positive/negative split. Learn nonnegative factors via multiplicative updates.
 d=X.shape[1];u=lambda Z:torch.cat([Z.relu(),(-Z).relu()],1)
 g=cg(s)
 V=torch.rand(k,2*d,generator=g)*.5
 def infer(A,steps=24):
  vu=V@V.T
  b=A@V.T
  y=b.clamp_min(1e-4)
  for j in range(steps):y=y*b/(y@vu+1e-7)
  return y
 A=u(X)
 Y=torch.rand(len(X),k,generator=g)
 for i in range(90):
  Y=Y*(A@V.T)/(Y@(V@V.T)+1e-7)
  V=V*(Y.T@A)/((Y.T@Y)@V+1e-7)
  a=V.norm(dim=1,keepdim=True).clamp_min(1e-7)
  V=V/a;Y=Y*a.T
 def f(Z):return infer(u(Z))@(V[:,:d]-V[:,d:])
 return f,k,V.numel(),float((infer(A[:1024])>1e-3).float().sum(1).mean()),dict(V=V)
class Sparse(nn.Module):
 def __init__(self,d,k,gate):
  super().__init__()
  self.encode=nn.Linear(d,k);self.decode=nn.Linear(k,d)
  self.gate=gate
  if gate:
   self.scale=nn.Parameter(torch.zeros(k))
   self.bias=nn.Parameter(torch.zeros(k))
 def forward(self,X):
  z=self.encode(X)
  if self.gate:
   a=(z-self.encode.bias)*self.scale.exp()+self.bias
   return (z>0)*a.relu(),z.relu()
  w,i=z.relu().topk(4)
  return torch.zeros_like(z).scatter(1,i,w),None
def sae(X,k,s,gated,iters):
 torch.manual_seed(s)
 d=X.size(1);mu=X.mean(0);sigma=(X-mu).square().mean().sqrt().clamp_min(1e-5)
 A=(X-mu)/sigma
 m=Sparse(d,k,gated);opt=torch.optim.Adam(m.parameters(),lr=.006)
 with torch.no_grad():m.decode.weight.copy_(m.encode.weight.T)
 inds=torch.randint(len(X),(iters,256),generator=cg(s+101))
 for i,row in enumerate(inds):
  u=A[row];v,aux=m(u)
  loss=F.mse_loss(m.decode(v),u)
  if gated:
   loss=loss+F.mse_loss(F.linear(aux,m.decode.weight.detach(),m.decode.bias.detach()),u)+.004*aux.sum(1).mean()
  opt.zero_grad(set_to_none=True);loss.backward()
  if i==int(.82*iters):opt.param_groups[0]['lr']=.001
  opt.step()
  with torch.no_grad():m.decode.weight.copy_(F.normalize(m.decode.weight,dim=0))
 m=m.eval().requires_grad_(False)
 def f(Z):return mu+sigma*m.decode(m((Z-mu)/sigma)[0])
 return f,k,npar(m)+d+1,float((m(A[:1024])[0]>1e-3).float().sum(1).mean()),dict(mu=mu,std=sigma,**m.state_dict())
def fit(X,mode,s):
 if mode=='native':return lambda Z:Z,0,0,32.,{}
 if mode=='mean':
  mu=X.mean(0)
  return lambda Z:mu.expand_as(Z),1,X.shape[1],0.,dict(mu=mu)
 if mode.startswith('kmeans'):return hardcoded(km(X,int(mode[6:]),s))
 if mode=='gmm':
  g=GaussianMixture(n_components=64,covariance_type='diag',random_state=s,reg_covar=1e-3,n_init=1,max_iter=80,tol=.003).fit(X.numpy())
  C=torch.tensor(g.means_,dtype=X.dtype);T=torch.tensor(g.covariances_,dtype=X.dtype)
  b=torch.tensor(g.weights_,dtype=X.dtype).log()-.5*(T.log()+C*C/T).sum(1)
  def recon(Z):return ((Z@(C/T).T-.5*Z.square()@(1./T).T+b).softmax(-1))@C
  return recon,64,64*65,-1.,dict(C=C,T=T,b=b)
 if mode=='hdbscan':
  v=PCA(n_components=8,random_state=s).fit_transform(X.numpy())
  labels=torch.tensor(HDBSCAN(min_cluster_size=30,min_samples=8,algorithm='kd_tree',n_jobs=1).fit_predict(v))
  k=int(labels.max()+1)
  if k<1:k=1;labels[:]=0
  c=torch.stack([X[labels==i].mean(0)for i in range(k)])
  f,n,co,act,data=hardcoded(c);data['labels']=labels
  return f,n,co,act,data
 if mode=='pca':
  m=PCA(n_components=16,random_state=s).fit(X.numpy())
  V=torch.tensor(m.components_);mu=X.mean(0)
  return lambda Z:mu+((Z-mu)@V.T)@V,16,V.numel()+mu.numel(),16.,dict(V=V,mu=mu)
 if mode=='nmf':return nmf(X,16,s)
 if mode in ('topk','gated','topk256'):return sae(X,256 if mode=='topk256' else 64,s,mode=='gated',1800)
 if mode=='local':
  C=km(X,8,s);ix=closest(X,C)
  f=[sae(X[ix==i],32,s+17*i,False,550) for i in range(8)]
  def run(Z):
   x=closest(Z,C);w=torch.zeros_like(Z)
   for i in range(8):
    j=x==i
    if j.any():w[j]=f[i][0](Z[j])
   return w
  return run,256,C.numel()+sum(u[2] for u in f),np.mean([u[3] for u in f]),dict(C=C,**{str(i)+'_'+k:v for i,t in enumerate(f)for k,v in t[-1].items()})
 raise KeyError(mode)
@torch.no_grad()
def evaluate_reconstruction(net,s,X,Z,f):
 st,q,x,c=stimulus(s,2,1024)
 z=torch.cat([f(v)for v in Z.split(512)])
 R2=1-float((Z-z).square().sum()/(Z-X.mean(0)).square().sum())
 def patch(i,p):return f(p.reshape(-1,net.d)).view_as(p)
 pr=st;ref=st
 score=[];agree=[]
 for qi in q:
  v=world(*ref,qi)
  x,c=encode(*pr,qi)
  y=net(x,c,patch=patch).argmax(2)
  native=net(x,c).argmax(2)
  score.append((y==v).all(1));agree.append((y==native).all(1))
  ref=(ref[0],ref[2],v);pr=(pr[0],pr[2],y)
 score=torch.stack(score);agree=torch.stack(agree)
 return dict(R2=R2,step1=float(score[0].float().mean()),step8=float(score.all(0).float().mean()),keep=float(agree[0].float().mean())),dict(score=score,agree=agree)
def main():
 modes=['native','mean','kmeans64','kmeans256','gmm','hdbscan','pca','nmf','topk','gated','local','topk256']
 for s in S:
  for name in arch:
   net=getnet(name,s);X=p_set(net,s,1,2048);Z=p_set(net,s,2,1024)
   assert X.shape==(24576,32)
   for mode in modes:
    p=Path('raw')/f'parts_{name}_{s}_{mode}'
    if p.with_suffix('.json').exists():continue
    t=time.perf_counter();f,k,count,act,d=fit(X,mode,s)
    tm=time.perf_counter()-t
    v,a=evaluate_reconstruction(net,s,X,Z,f)
    u=dict(net=name,seed=s,mode=mode,k=k,parameters=count,active=act,time=tm,**v,noise=float((d['labels']==-1).float().mean())if 'labels'in d else 0.)
    atomicnp(p.with_suffix('.npz'),**a,**d)
    jdump(p.with_suffix('.json'),u)
    print(s,name,mode,k,round(tm,2),[round(x,4)for x in v.values()],flush=True)
 from relate import agg
 rows=[json.loads(f.read_text())for f in Path('raw').glob('parts_*.json')]
 dump('summary/B1_parts_seed.csv',rows)
 dump('summary/B1_parts.csv',agg(rows,['net','mode'],['k','parameters','active','time','R2','step1','step8','keep','noise']))
if __name__=='__main__':main()

